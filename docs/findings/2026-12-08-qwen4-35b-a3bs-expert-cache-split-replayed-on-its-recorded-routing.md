# Qwen4-35B-A3B's expert cache split into a fixed part and an LRU, replayed on its decode routing recorded on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: core / expert residency: the expert cache's fixed part (calibration order, no host copy) against its LRU,
  and swaps between them, for Qwen4-35B-A3B trellis at the 12, 16 and 24 GB classes' budgets and the rtx5090
  profile's, replayed on the CPU by the policy model
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/855, https://github.com/gpillon/ignis/issues/853,
  https://github.com/gpillon/ignis/issues/857, https://github.com/gpillon/ignis/issues/859,
  https://github.com/gpillon/ignis/issues/915,
  [the pinned hot set measured on the 5090](2026-10-18-pinned-hot-set-measured-on-the-5090.md),
  [Qwen4-35B-A3B's expert residency step in its parts](2026-12-08-qwen4-35b-a3bs-expert-residency-step-in-its-parts-on-the-rtx-5090.md)
- Superseded by: none
- Summary: Replayed on 37,067 decode tokens recorded on the RTX 5090, Qwen4-35B-A3B's calibration-fixed part costs demand at 12-16 GB: nothing fixed, 4 GiB LRU 1 GiB short, swaps off; decode-ranked, miss-swapped: 16 GB demand x0.985, copies x1.10

## Question

Spec #853 splits an offloaded expert cache into a **fixed part** (the calibration-hottest whole experts, no copy in
host RAM) and an **LRU** (the rest, which keeps its host copy), sized by one field, `vram.expert_lru_bytes`, whose
`auto` value each card class's profile writes. For Qwen4-35B-A3B trellis:

1. Per card class, what do demand bytes and the hit rate per decoded token do as the LRU's share of the cache falls,
   and which LRU size is the class's default?
2. Do swaps (an LRU projection that keeps coming back takes the place of the coldest fixed one of its class, at
   rebalancing's checks) give less demand than the calibration-fixed part, and at what write-back?
3. (The follow-up below.) Is what a fixed part costs at 12 and 16 GB its calibration order (a wrong set) or the swap
   rule (churn)?

Flash-Next's half of both questions (its rtx5090 split against today's 2 GiB pin, its swaps) is not answered here:
not done, by owner decision.

## Evidence

**The recording.** `IGNIS_ROUTING_TRACE` (#855 phase 2a) recorded every plain decode round's selection (top 8) and
the router lookahead's ranking (top 16) while `ignis-bench qwen4-compare` served the model on the RTX 5090
(2026-12-08, one start, drafting off, a device-only load with `IGNIS_FN_FIXED_SLOTS=0`): 40 recorded agent requests,
the bench's 8,192-token prompts and its short prompts, replies of up to 512 tokens, up to 4 requests at once. The
bench's timings of that run are void, and not only because builds ran beside it: under the recorder every decode
round runs eagerly, outside the decode graphs (`kernel/src/flash_next/program.cu`), and `IGNIS_FN_FIXED_SLOTS=0`
runs the residency's step on a load that holds every expert, so neither the round nor the step is the served one.
Only the routing is used. One file, 37,189 rows over
34,121 rounds; the cut (`qwen4_cut_records`) keeps the 97 sequences of 32 tokens or more, 37,067 tokens, and leaves
15 shorter ones out. The recording is aligned: layer l's lookahead top 16 holds 74.1% of layer l+1's selection
(chance 6.2%), as Flash-Next's converter traces hold 76%.

**The replay.** `crates/core/tests/qwen4_routing_replay.rs`, `qwen4_replay_study` (24 minutes on 3 threads):

```
IGNIS_QWEN4_DIR=<model dir> IGNIS_QWEN4_TRACES=<model dir>/routing-traces IGNIS_REPLAY_STUDY=1 IGNIS_REPLAY_THREADS=3 \
  cargo test -p ignis-core --test qwen4_routing_replay -- --ignored --nocapture qwen4_replay_study
```

- **Policy.** The residency's policy model (`ResidencyModel`), warm-started in calibration order, with the served
  levers: rebalancing every 16 rounds by 64 MiB extents, the ring lent to the LRU between prompts, the lookahead's
  prefetch 16 wide at the default budget.
- **Split.** The fixed part is whole experts in calibration order (the sidecar's `expert_traffic`, 145,033,280
  selections) up to the class pools' bytes less the LRU asked, each class keeping its LRU minimum (4 lanes x (8 +
  16) slots), as `vram.expert_lru_bytes` splits a load (#857).
- **Protocols.** One serving life, the sequences decoded in recorded order, at 1 lane (37,067 tokens) and at 4 lanes
  (consecutive sequences together, each group for its shortest: 23,232 tokens); and turns at 1 lane, a 2,048-token
  prompt then 512 decoded tokens (7,168 tokens), whose prompts evict the LRU and leave the fixed part.
- **Swaps.** The study's rule at rebalancing's checks: every 16 rounds at most 4, an LRU projection whose reloads
  (decayed by half every 64 checks, 2 at least) pass the uses of the coldest fixed one of its class.
- **Copies** are demand plus prefetch: every byte the decode copies to the card, whose wait is most of an offloaded
  step's (#854).

**Budgets.** The expert cache each budget's plan leaves (`qwen4_budgets`, `plan_vram` beside the logged loads'
lines): the rtx5090 profile's (12.13 GB, every expert) and a 24 GB card at 1M tokens (every expert) are device-only;
16 GB as #854's load logged it, 9.03 GB (74.5% of the experts; at the profile's 512K tokens the KV pool is the same
8,192 pages and the cache the same); 12 GB at 256K tokens, 4.74 GB with the 16 GB card's reserve and 5.63 GB with the
headroom alone; 12 GB at 1M, 2.89 GB; and a cache 1 GiB short of every expert, 11.06 GB, as a card that holds nearly
every expert plans (half a gigabyte short, the spec's example, plans device-only: today's 0.61 GB staging ring is
more than it saves). The 12 GB, 24 GB and short budgets use the 16 GB load's lines (4 lanes, a 2,048-token chunk).

**Anchor.** #854's 16 GB load served 98.9% of decode uses from the cache (its `/metrics`, 1 and 4 requests); the
replay's all-LRU 16 GB cache hits 99.47% (1 lane), 99.29% (4 lanes) and 99.31% (turns). The replay misses about
half what the served load did, so it ranks the splits; its absolute demand is not the served one.

**The calibration order against the decode.** Of the recording's 11,861,440 decode selections (`traces/*/experts.i16`
counted per layer and expert), the whole experts taken hottest first, by calibration in `warm_start_order`'s order
(`work/converter.json`'s counts, descending, ties by layer and expert; the class minima not applied) and by the
recording's own counts, until their bytes reach a column's, serve:

| fixed bytes | calibration-hottest | the recording's own hottest | uniform |
|--:|--:|--:|--:|
| 0.5 GB | 4.1% | 21.5% | 4.1% |
| 1 GB | 8.2% | 32.3% | 8.2% |
| 2 GB | 16.1% | 48.1% | 16.5% |
| 4 GB | 33.6% | 69.7% | 33.0% |
| 8 GB | 67.1% | 93.5% | 66.0% |

Per layer the 256 calibration counts rank-correlate with the 256 recorded ones at 0.41 (Spearman, mean of 40 layers;
-0.00 against the layer before or after, so the map is aligned), and their top 16 share one expert with the decode's
top 16 in a typical layer. The alignment above is the share of layer l+1's recorded selection in layer l's recorded
top 16, over every ninth row. These three were computed by short scripts over the files named, not committed.

**The matrix.** Swaps off; in brackets the change against the all-LRU cache of the same budget and protocol. Host
pool: what host RAM holds of the experts, every projection outside the fixed part.

16 GB (9.03 GB of cache, 3.1 GB of experts off the card):

| LRU asked | LRU GB | fixed GB | host pool GB | demand MB/token, 1 lane / 4 lanes / turns | hit %, 1 / 4 / turns | copies MB/token, 1 / 4 / turns |
|---|--:|--:|--:|--:|--:|--:|
| all | 9.03 | 0.00 | 12.13 | 1.765 / 2.358 / 2.288 | 99.47 / 99.29 / 99.31 | 9.809 / 15.303 / 11.351 |
| 8192 MiB | 8.59 | 0.45 | 11.68 | 1.803 (+2%) / 2.471 (+5%) / 2.341 (+2%) | 99.45 / 99.24 / 99.30 | 9.905 (+1%) / 15.972 (+4%) / 11.428 (+1%) |
| 7168 MiB | 7.52 | 1.52 | 10.61 | 1.991 (+13%) / 2.742 (+16%) / 2.447 (+7%) | 99.38 / 99.15 / 99.24 | 10.976 (+12%) / 17.407 (+14%) / 12.118 (+7%) |
| 6144 MiB | 6.44 | 2.59 | 9.54 | 2.129 (+21%) / 3.004 (+27%) / 2.634 (+15%) | 99.33 / 99.06 / 99.21 | 11.690 (+19%) / 18.937 (+24%) / 12.583 (+11%) |
| 4096 MiB | 4.29 | 4.74 | 7.39 | 2.436 (+38%) / 3.578 (+52%) / 2.903 (+27%) | 99.21 / 98.81 / 99.04 | 13.171 (+34%) / 22.407 (+46%) / 14.573 (+28%) |
| 2048 MiB | 2.15 | 6.89 | 5.24 | 3.232 (+83%) / 4.483 (+90%) / 3.484 (+52%) | 98.93 / 98.49 / 98.88 | 17.354 (+77%) / 27.057 (+77%) / 17.825 (+57%) |
| 1024 MiB | 1.07 | 7.96 | 4.17 | 4.354 (+147%) / 5.834 (+147%) / 4.633 (+102%) | 98.52 / 97.96 / 98.44 | 22.944 (+134%) / 32.188 (+110%) / 23.598 (+108%) |
| 512 MiB | 0.54 | 8.50 | 3.63 | 5.720 (+224%) / 7.757 (+229%) / 6.047 (+164%) | 98.19 / 97.49 / 98.10 | 27.407 (+179%) / 36.114 (+136%) / 28.148 (+148%) |

12 GB at 256K (4.74 GB of cache, 7.4 GB off the card):

| LRU asked | LRU GB | fixed GB | host pool GB | demand MB/token, 1 lane / 4 lanes / turns | hit %, 1 / 4 / turns | copies MB/token, 1 / 4 / turns |
|---|--:|--:|--:|--:|--:|--:|
| all | 4.74 | 0.00 | 12.13 | 19.221 / 30.026 / 19.962 | 94.67 / 91.59 / 94.48 | 53.113 / 61.547 / 53.688 |
| 4096 MiB | 4.29 | 0.45 | 11.68 | 20.928 (+9%) / 32.737 (+9%) / 21.573 (+8%) | 94.19 / 90.66 / 94.00 | 55.720 (+5%) / 64.322 (+5%) / 56.056 (+4%) |
| 3072 MiB | 3.22 | 1.52 | 10.61 | 26.001 (+35%) / 40.023 (+33%) / 26.779 (+34%) | 92.69 / 88.31 / 92.52 | 62.831 (+18%) / 71.666 (+16%) / 63.455 (+18%) |
| 2048 MiB | 2.15 | 2.59 | 9.54 | 32.473 (+69%) / 49.214 (+64%) / 33.230 (+66%) | 90.84 / 85.41 / 90.63 | 70.727 (+33%) / 80.899 (+31%) / 71.487 (+33%) |
| 1024 MiB | 1.07 | 3.67 | 8.46 | 42.832 (+123%) / 65.379 (+118%) / 43.632 (+119%) | 88.16 / 80.56 / 87.86 | 82.304 (+55%) / 97.080 (+58%) / 83.219 (+55%) |
| 512 MiB | 0.54 | 4.20 | 7.93 | 55.183 (+187%) / 81.764 (+172%) / 55.858 (+180%) | 85.38 / 77.47 / 85.14 | 94.847 (+79%) / 113.466 (+84%) / 95.611 (+78%) |

The other 12 GB budgets, all-LRU and the smallest fixed part replayed:

| budget | LRU asked | fixed GB | demand MB/token, 1 lane / 4 lanes / turns | hit %, 1 / 4 / turns |
|---|---|--:|--:|--:|
| 12 GB at 256K, headroom alone (5.63 GB) | all | 0.00 | 12.694 / 19.818 / 13.597 | 96.43 / 94.18 / 96.18 |
| | 5120 MiB | 0.26 | 13.230 (+4%) / 20.591 (+4%) / 14.152 (+4%) | 96.25 / 94.04 / 96.05 |
| | 4096 MiB | 1.33 | 16.012 (+26%) / 24.412 (+23%) / 16.830 (+24%) | 95.43 / 92.85 / 95.25 |
| 12 GB at 1M (2.89 GB) | all | 0.00 | 43.465 / 69.113 / 43.581 | 88.44 / 81.06 / 88.34 |
| | 2560 MiB | 0.21 | 45.686 (+5%) / 72.722 (+5%) / 45.798 (+5%) | 87.93 / 79.73 / 87.82 |
| | 2048 MiB | 0.75 | 53.128 (+22%) / 83.458 (+21%) / 53.220 (+22%) | 86.04 / 77.04 / 85.94 |

1 GiB short (11.06 GB of cache, 10.96 GB in the class pools):

| LRU asked | LRU GB | fixed GB | host pool GB | demand MB/token, 1 lane / 4 lanes / turns | hit %, 1 / 4 / turns | copies MB/token, 1 / 4 / turns |
|---|--:|--:|--:|--:|--:|--:|
| all | 10.96 | 0.00 | 12.13 | 0.252 / 0.186 / 0.347 | 99.90 / 99.94 / 99.87 | 1.968 / 1.481 / 2.438 |
| 10240 MiB | 10.74 | 0.22 | 11.91 | 0.252 (+0%) / 0.187 (+1%) / 0.347 (+0%) | 99.90 / 99.94 / 99.87 | 1.968 (+0%) / 1.486 (+0%) / 2.438 (+0%) |
| 8192 MiB | 8.59 | 2.37 | 9.76 | 0.251 (-0%) / 0.207 (+11%) / 0.346 (-0%) | 99.90 / 99.92 / 99.87 | 1.967 (-0%) / 1.629 (+10%) / 2.436 (-0%) |
| 7168 MiB | 7.52 | 3.44 | 8.69 | 0.252 (+0%) / 0.209 (+12%) / 0.347 (+0%) | 99.90 / 99.92 / 99.87 | 1.969 (+0%) / 1.649 (+11%) / 2.441 (+0%) |
| 6144 MiB | 6.44 | 4.51 | 7.62 | 0.251 (-0%) / 0.214 (+15%) / 0.348 (+0%) | 99.90 / 99.93 / 99.87 | 1.971 (+0%) / 1.719 (+16%) / 2.446 (+0%) |
| 5120 MiB | 5.37 | 5.59 | 6.54 | 0.251 (-0%) / 0.192 (+3%) / 0.347 (+0%) | 99.90 / 99.93 / 99.87 | 1.970 (+0%) / 1.531 (+3%) / 2.445 (+0%) |
| 4096 MiB | 4.29 | 6.66 | 5.47 | 0.251 (-0%) / 0.209 (+12%) / 0.348 (+0%) | 99.90 / 99.93 / 99.87 | 1.971 (+0%) / 1.657 (+12%) / 2.458 (+1%) |
| 3072 MiB | 3.22 | 7.74 | 4.39 | 0.250 (-1%) / 0.228 (+23%) / 0.352 (+1%) | 99.90 / 99.91 / 99.87 | 1.973 (+0%) / 1.783 (+20%) / 2.484 (+2%) |
| 2560 MiB | 2.68 | 8.27 | 3.86 | 0.248 (-2%) / 0.279 (+50%) / 0.355 (+2%) | 99.90 / 99.90 / 99.87 | 1.974 (+0%) / 2.195 (+48%) / 2.510 (+3%) |
| 2048 MiB | 2.15 | 8.81 | 3.32 | 0.247 (-2%) / 0.278 (+49%) / 0.359 (+3%) | 99.90 / 99.89 / 99.87 | 1.969 (+0%) / 2.238 (+51%) / 2.544 (+4%) |
| 1536 MiB | 1.61 | 9.35 | 2.78 | 0.248 (-2%) / 0.359 (+93%) / 0.363 (+5%) | 99.90 / 99.86 / 99.87 | 2.006 (+2%) / 2.931 (+98%) / 2.581 (+6%) |
| 1024 MiB | 1.07 | 9.88 | 2.25 | 0.262 (+4%) / 0.397 (+113%) / 0.379 (+9%) | 99.90 / 99.84 / 99.86 | 2.170 (+10%) / 3.500 (+136%) / 2.737 (+12%) |
| 512 MiB | 0.54 | 10.42 | 1.71 | 0.368 (+46%) / 0.493 (+165%) / 0.475 (+37%) | 99.86 / 99.81 / 99.83 | 3.360 (+71%) / 5.212 (+252%) / 3.922 (+61%) |

**Swaps**, against the calibration-fixed part of the same split (demand on against off, and per token without and
with them, the write-back per token, the swaps against the rule's cap of 4 a check):

| budget, LRU asked | demand, 1 lane / 4 lanes / turns | demand MB/token off -> on, 1 lane / 4 lanes / turns | write-back MB/token, 1 / 4 / turns | of the cap |
|---|--:|--:|--:|--:|
| 16 GB, 8192 MiB | +2.1% / -1.7% / -2.5% | 1.803 -> 1.841 / 2.471 -> 2.429 / 2.341 -> 2.284 | 0.185 / 0.063 / 0.122 | 73% / 97% / 75% |
| 16 GB, 4096 MiB | -4.4% / -3.1% / -1.5% | 2.436 -> 2.329 / 3.578 -> 3.466 / 2.903 -> 2.860 | 0.147 / 0.038 / 0.093 | 100% / 100% / 99% |
| 16 GB, 2048 MiB | -10.8% / -4.4% / -7.1% | 3.232 -> 2.882 / 4.483 -> 4.287 / 3.484 -> 3.236 | 0.147 / 0.037 / 0.167 | 100% / 100% / 99% |
| 12 GB at 256K, 4096 MiB | -4.4% / -2.9% / -2.9% | 20.928 -> 20.012 / 32.737 -> 31.806 / 21.573 -> 20.943 | 0.218 / 0.047 / 0.213 | 100% / 100% / 98% |
| 12 GB at 256K, 512 MiB | -27.6% / -17.7% / -14.8% | 55.183 -> 39.956 / 81.764 -> 67.322 / 55.858 -> 47.577 | 0.172 / 0.049 / 0.181 | 100% / 100% / 100% |
| 1 GiB short, 4096 MiB | -0.3% / +5.3% / -0.4% | 0.251 -> 0.250 / 0.209 -> 0.220 / 0.348 -> 0.346 | 0.066 / 0.032 / 0.060 | 98% / 98% / 89% |

With nothing fixed a swap has nothing to demote: the study asserts that the runs with and without swaps count the
same there, and they do. The raw log is `.scratch/855c/study.log` of the worktree that ran it.

### Calibration or swapping: the variants

`qwen4_swap_variants`, in the same file under the same variable, replays the swap rule with one factor changed at a
time and the fixed part in another order, at 16 GB, 12 GB at 256K and 1 GiB short, fixed parts of 0.5, 1, 2 and 4 GB
asked and 1 GiB short's 4 GiB LRU (6.66 GB fixed), the study's levers and three protocols (two runs, 18 and 9 minutes
on 3 threads; the logs are `.scratch/855v/stage1.log` and `stage2.log` of the worktree that ran them):

```
IGNIS_QWEN4_TRACES=<model dir>/routing-traces IGNIS_REPLAY_STUDY=1 IGNIS_REPLAY_THREADS=3 IGNIS_REPLAY_RANKS=calibration,decode-in \
  cargo test -p ignis-core --test qwen4_routing_replay -- --ignored --nocapture qwen4_swap_variants
IGNIS_QWEN4_TRACES=<model dir>/routing-traces IGNIS_REPLAY_STUDY=1 IGNIS_REPLAY_THREADS=3 IGNIS_REPLAY_RANKS=decode-out \
  IGNIS_REPLAY_RULES='today;reloads=used;reloads=misses' cargo test -p ignis-core --test qwen4_routing_replay -- --ignored --nocapture qwen4_swap_variants
```

- **Rules**: today's (the study's) and each with one factor changed: the reloads counted as the demand misses and
  the prefetches a selection then used (`used`), or the demand misses alone (`misses`), in place of every copy; a
  margin, a swap only once the LRU projection's reloads pass k times the fixed one's uses (k = 1.5, 2, 4); a check
  every 64 rounds, the counts still halving every 1,024; one swap a check. Beside each run: the swaps' share of the
  rule's cap, and the swaps undone within 64 rounds (4 of today's checks) and within 1,024 (the counts' half-life),
  their promoted projection demoted again or their demoted one promoted again. Today's rule replays the study's
  swaps to the swap (9,065, 1,428 and 1,588 at 1 GiB short's 4 GiB LRU).
- **Orders**: the calibration's, as loaded; the recording's own decode selections over the tokens replayed
  (`decode-in`, an order no load can have: the most the order can serve of the selections, not a bound on demand,
  which the decode-ordered part with swaps goes below); and out of sample (`decode-out`): the recorded sequences in two
  halves in recorded order (48 sequences, 18,749 tokens; 49, 18,318), each replayed with the fixed part in the other
  half's decode order and the two summed, beside the all-LRU cache and the calibration-fixed part replayed on the same
  halves. Halves in recorded order, not every other sequence: every other sequence ranks the rest almost as well as
  they rank themselves (48.0% of the selections in 2 GB against 49.1%), the halves do not (45.4% and 35.1% against
  58.8% and 43.9%), and the calibration's order serves 14.7% and 17.5% (counted by a short script over the trace
  files, `.scratch/855v/oos_share.py`, not committed). A half holds about 7 turns of the turns protocol. Only the fixed part's order changes: the class
  pools and the warm start stay the calibration's.

Demand per token against the all-LRU cache of the same budget, protocol and tokens, %, 1 lane / 4 lanes / turns; the
calibration-fixed part with each rule, and with no swap in the decode's own order:

| budget | fixed GB | swaps off | today's | used | misses | k = 4 | 64 rounds | 1 a check | decode-in, off |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 GB | 0.50 | +6.2 / +4.7 / +2.7 | +3.8 / +4.0 / -0.2 | +3.4 / +3.2 / -0.1 | +0.7 / +1.8 / +2.4 | +3.2 / +4.0 / +0.9 | -0.1 / +3.8 / +1.4 | +5.2 / +4.5 / +2.8 | -0.3 / +3.0 / -0.6 |
| 16 GB | 1.00 | +8.1 / +10.0 / +4.8 | +4.0 / +7.6 / +4.4 | +2.4 / +5.6 / +3.3 | +2.9 / +5.7 / +4.4 | +2.3 / +8.1 / +2.8 | +3.9 / +8.3 / +3.1 | +4.2 / +10.4 / +3.9 | -1.1 / +3.7 / -0.2 |
| 16 GB | 2.00 | +18.3 / +21.9 / +10.9 | +9.7 / +18.6 / +9.5 | +6.2 / +13.7 / +6.5 | +9.6 / +12.3 / +8.6 | +11.8 / +18.1 / +9.2 | +12.0 / +18.5 / +9.2 | +13.6 / +19.7 / +11.0 | +0.3 / +4.8 / -0.1 |
| 16 GB | 4.00 | +30.9 / +43.7 / +19.8 | +17.8 / +35.6 / +18.7 | +2.5 / +23.1 / +6.7 | +4.0 / +20.5 / +8.3 | +15.3 / +35.7 / +16.4 | +21.8 / +37.4 / +15.7 | +24.3 / +40.4 / +18.4 | +1.0 / +8.8 / -2.3 |
| 12 GB at 256K | 0.50 | +10.3 / +10.1 / +9.4 | +5.3 / +6.6 / +5.7 | +1.9 / +4.2 / +2.9 | +1.4 / +4.5 / +3.3 | +5.1 / +6.8 / +5.6 | +6.2 / +7.5 / +7.0 | +7.8 / +7.9 / +7.7 | +1.9 / +4.2 / +1.1 |
| 12 GB at 256K | 1.00 | +22.0 / +21.0 / +21.1 | +14.0 / +16.3 / +14.8 | +3.4 / +10.8 / +7.6 | +4.3 / +10.1 / +7.7 | +12.0 / +16.4 / +13.1 | +16.1 / +19.4 / +17.6 | +21.0 / +20.0 / +19.9 | +4.9 / +6.6 / +3.6 |
| 12 GB at 256K | 2.00 | +50.7 / +46.0 / +48.9 | +40.0 / +37.5 / +40.4 | +11.8 / +25.2 / +22.3 | +12.3 / +26.2 / +22.7 | +29.9 / +35.9 / +37.2 | +41.5 / +40.9 / +45.1 | +47.2 / +43.8 / +47.8 | +12.6 / +12.9 / +8.2 |
| 12 GB at 256K | 4.00 | +158.6 / +147.0 / +153.1 | +101.7 / +107.1 / +120.3 | +37.0 / +92.4 / +86.6 | +37.5 / +92.9 / +85.3 | +98.1 / +107.0 / +119.7 | +117.6 / +130.4 / +139.4 | +130.0 / +132.3 / +144.3 | +44.0 / +36.9 / +34.0 |
| 1 GiB short | 0.50 | +0.0 / +0.6 / +0.0 | +0.0 / -0.7 / +0.0 | +0.0 / +0.5 / +0.0 | +0.0 / +0.2 / +0.0 | +0.0 / -0.2 / +0.0 | +0.0 / -0.0 / +0.0 | +0.0 / +0.2 / +0.0 | +0.9 / +13.5 / +0.2 |
| 1 GiB short | 2.00 | -0.1 / +10.2 / -0.1 | -0.1 / +1.2 / -0.1 | -0.1 / +1.4 / -0.1 | -0.1 / +10.3 / -0.1 | -0.1 / +1.4 / -0.1 | -0.1 / +1.9 / -0.1 | -0.1 / +2.5 / -0.1 | +0.9 / -4.9 / -1.8 |
| 1 GiB short | 6.66 | -0.3 / +12.1 / +0.3 | -0.6 / +18.0 / -0.2 | -0.5 / +16.0 / -0.0 | -1.1 / +6.1 / -0.1 | -0.7 / +17.2 / -0.0 | -0.5 / +6.8 / +0.1 | -0.6 / +10.0 / +0.2 | +2.0 / +3.3 / -5.8 |

The variants' smallest part costs more than the matrix's: at 16 GB, one lane, swaps off, 0.50 GB fixed adds 6.2%
(1.874 MB a token against the all-LRU cache's 1.765) where the matrix's 0.45 GB adds 2.2% (1.803), on the same
all-LRU cache and the same split code, which takes the part asked by its bytes here and by the LRU's bytes in the
matrix. The 0.05 GB between them, a few dozen whole experts, costs 4 points where the next half gigabyte costs 2
(+8.1% at 1 GB). Why is not established: the experts that step adds, and the classes they come from, were not
examined. Either way every fixed part at 16 GB costs more than the defaults' 2%, so the defaults do not move.

The geometric mean of demand against the all-LRU cache's, over every fixed part and protocol (1 GiB short's 1 and
4 GB rows are in the log): at 16 GB swaps off x1.146, today's x1.107, used x1.062, misses x1.066, k = 4 x1.103,
decode-in x1.014; at 12 GB x1.496, x1.373, x1.224, x1.226, x1.354 and x1.134; 1 GiB short x1.025 to x1.014 whatever
the rule. Over all 39 rows: swaps off x1.192, today's x1.146, used x1.090, misses x1.093, k = 1.5, 2 and 4 x1.146,
x1.142 and x1.139, 64 rounds x1.156, one a check x1.171; decode-in x1.050. The fixed GB column is the host RAM a
row saves; the hit rate, 99.29-99.47% for the all-LRU cache at 16 GB, falls to 98.91% at worst calibration-fixed, and
at 12 GB from 91.59-94.67% to 79.55% (every row's is in the log).

What the rules' swaps do (calibration-fixed, the runs that swap; 16 GB | 12 GB at 256K):

| rule | undone within 64 / 1,024 rounds, % | of the cap, % | write-back MB/token | the fixed part's share of the selections against swaps off, points |
|---|--:|--:|--:|--:|
| today's | 87-97 / 90-99 \| 47-97 / 50-98 | 76-100 \| 98-100 | 0.057-0.208 \| 0.036-0.216 | -0.2 to +0.4 \| +0.2 to +3.2 |
| used | 0-2 / 0-8 \| 0 / 0-4 | 4-53 \| 10-100 | 0.005-0.101 \| 0.012-0.192 | 0 to +2.1 \| +0.7 to +17.0 |
| misses | 0 / 0-5 \| 0 / 0-3 | 2-43 \| 9-100 | 0.004-0.058 \| 0.011-0.185 | -0.1 to +1.9 \| +0.6 to +14.8 |
| k = 4 | 86-96 / 90-99 \| 47-95 / 50-98 | 44-100 \| 33-100 | 0.054-0.200 \| 0.017-0.181 | -0.2 to +0.4 \| +0.2 to +3.4 |
| 64 rounds | 54-91 / 62-97 \| 6-84 / 10-90 | 71-100 \| 99-100 | 0.014-0.058 \| 0.010-0.054 | -0.2 to +0.1 \| +0.1 to +2.4 |
| 1 a check | 78-98 / 81-98 \| 14-96 / 21-97 | 85-100 \| 99-100 | 0.015-0.053 \| 0.007-0.057 | 0 to +0.1 \| 0 to +1.6 |

Out of sample, on the halves (the all-LRU demand 1.782 / 2.402 / 2.374 MB a token at 16 GB, 19.245 / 30.100 /
20.052 at 12 GB, 0.255 / 0.222 / 0.356 1 GiB short): demand against the all-LRU cache, %, and for the decode-ordered
part with swaps on misses its copies (demand and prefetch) against the all-LRU's, %, and its write-back:

| budget | fixed GB | calibration, off | decode-out, off | + today's | + used | + misses | copies, + misses | write-back MB/token, + misses |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 GB | 0.50 | +5.4 / +4.0 / +0.2 | +0.3 / +3.0 / +2.4 | +2.9 / +2.8 / +0.1 | +1.8 / +1.6 / +0.1 | -2.1 / -0.8 / -1.4 | +0.6 / +2.7 / +9.6 | 0.012 / 0.010 / 0.029 |
| 16 GB | 1.00 | +7.0 / +9.0 / +1.9 | +4.1 / +4.9 / +2.1 | +0.1 / +3.7 / +0.3 | +2.6 / +1.4 / +0.8 | +0.0 / -0.5 / -2.5 | +4.1 / +4.0 / +9.0 | 0.017 / 0.013 / 0.038 |
| 16 GB | 2.00 | +15.8 / +20.1 / +6.7 | +2.4 / +8.7 / +0.8 | +3.8 / +6.4 / +1.3 | +0.6 / +3.3 / -1.5 | -2.4 / -0.2 / -3.6 | +7.1 / +9.6 / +13.3 | 0.025 / 0.017 / 0.053 |
| 16 GB | 4.00 | +29.6 / +41.0 / +13.6 | +5.0 / +13.5 / +3.3 | +4.0 / +12.7 / -0.5 | -2.3 / +5.6 / -0.3 | -4.1 / +1.7 / -2.3 | +14.6 / +14.5 / +28.5 | 0.041 / 0.026 / 0.075 |
| 12 GB at 256K | 0.50 | +10.2 / +9.5 / +8.7 | +4.9 / +7.0 / +3.7 | +4.1 / +5.3 / +3.9 | +0.1 / +2.3 / +1.5 | -0.6 / +2.1 / +0.6 | +1.6 / +1.1 / +1.5 | 0.027 / 0.018 / 0.069 |
| 12 GB at 256K | 1.00 | +22.0 / +20.4 / +20.1 | +9.4 / +11.6 / +7.6 | +8.7 / +9.4 / +7.3 | +1.4 / +5.8 / +3.2 | +0.3 / +5.1 / +2.0 | +2.7 / +2.6 / +3.3 | 0.044 / 0.025 / 0.093 |
| 12 GB at 256K | 2.00 | +50.3 / +46.1 / +46.1 | +20.6 / +22.7 / +16.6 | +18.4 / +19.5 / +16.3 | +5.3 / +14.7 / +8.9 | +3.7 / +13.7 / +8.5 | +5.7 / +6.8 / +7.3 | 0.072 / 0.033 / 0.127 |
| 1 GiB short | 0.50 | +0.0 / +0.3 / +0.0 | +1.2 / +4.0 / -0.8 | +0.3 / +12.2 / -0.9 | -0.3 / +10.8 / -0.6 | -1.9 / +2.7 / -1.0 | +2.2 / +7.2 / +1.1 | 0.003 / 0.003 / 0.002 |
| 1 GiB short | 4.00 | -0.1 / +6.9 / +0.1 | +0.2 / -2.9 / -4.7 | +0.0 / -0.6 / -5.0 | -2.7 / -1.5 / -5.0 | -8.1 / -4.9 / -6.8 | +4.7 / +2.5 / +1.2 | 0.007 / 0.005 / 0.007 |
| 1 GiB short | 6.66 | -0.3 / +5.6 / -0.1 | +2.6 / -4.7 / -7.9 | +0.0 / -4.3 / -8.1 | -5.3 / -3.1 / -10.2 | -11.2 / -8.4 / -12.1 | +14.7 / +3.9 / +4.9 | 0.012 / 0.009 / 0.012 |

Geometric means over every fixed part and protocol: at 16 GB calibration x1.123, decode-out x1.042, with today's rule
x1.031, used x1.011, misses x0.985 (copies x1.096); at 12 GB x1.487, x1.232, x1.201, x1.130, x1.122 (copies x1.082);
1 GiB short x1.012 to x0.962; over all 39 rows (those left out are in the log) x1.176, x1.080, x1.065, x1.038,
x1.016. The hit rate of the decode-ordered part with swaps on misses is the all-LRU cache's at 16 GB (99.23-99.47%
against 99.26-99.46%) and 1 GiB short, and at 12 GB falls to 86.78% at 4 GB fixed (91.54-94.67%). Today's
rule undoes 85-98% of its swaps within 64 rounds on the decode-ordered part at 16 GB, misses 0-2%.

## Finding

Observed:

- **At 12 and 16 GB every fixed part costs demand, in every protocol.** The smallest one the grid fixes, 0.45 GB at
  16 GB, adds 2.2% (1 lane), 4.8% (4 lanes) and 2.3% (turns); 0.26 GB at 12 GB with the headroom alone adds 4%; and
  the cost grows steadily with the fixed part, to +27-52% at 4.7 GB fixed on 16 GB. Turns, whose prompts evict the LRU
  and spare the fixed part, do not reverse it.
- **The calibration order carries no more of the decode than chance at the top.** Its hottest experts serve the share
  of the recorded selections their bytes would serve uniformly (4.1% at 0.5 GB, 16.1% at 2 GB), where the
  recording's own hottest serve five to three times as much (21.5%, 48.1%). Fixing them takes their slots from the
  LRU, which was holding what the decode actually reuses.
- **When little is missing the fixed part is nearly free.** With the cache 1 GiB short, one lane stays within 2% of the
  all-LRU demand down to a 1.5 GiB LRU and turns down to 3 GiB; at four lanes the replay scatters (+3% at 5 GiB, +11-15% at 6-8
  GiB, +12% at 4 GiB, +23% at 3 GiB, +49% at 2 GiB) around a base ten times smaller than 16 GB's (0.186 against
  2.358 MB/token: +12% is 0.023 MB a token).
- **Swaps cut demand against the calibration-fixed part in most rows, never to the all-LRU cache's,** and the rule
  sits at 89-100% of its cap of 4 a check wherever 1.5 GB or more is fixed (73-97% at 16 GB's 0.45 GB, 98-100% at 12 GB's): what they can recover is the cap's, not the swap's. (2026-12-08, the variants below: the cap binds today's rule
  because it churns; counted on demand misses the rule stays under half its cap at 16 GB.)
  They do not cut it everywhere (16 GB at 8192 MiB, one lane: +2.1%; 1 GiB short at 4096 MiB, four lanes: +5.3%), and
  they write back 0.03-0.22 MB a token.

Inferred, the defaults (`vram.expert_lru_bytes` per class, Qwen4-35B-A3B trellis; the criterion: the smallest LRU
whose demand stays within 2% of the all-LRU cache's at 1 and 4 lanes and in turns, about what Flash-Next's 2 GiB
pinned hot set, which its rtx5090 profile ships, was replayed to cost):

| class | its budget | LRU default | host RAM for experts | why |
|---|---|---|--:|---|
| `rtx-16gb` | 9.03 GB of cache at 512K | the whole cache: any value of 12,130,058,240 bytes or more (`12G`) | 12.13 GB | no fixed part passes: 0.45 GB costs +2.2-4.8% |
| `rtx-12gb` | 4.74-5.63 GB at 256K | the whole cache (`12G`) | 12.13 GB | no fixed part passes: 0.26-0.45 GB costs +4-9% |
| `rtx-24gb` | every expert at 1M (device-only) | `4G` | 5.47 GB at 1 GiB short | a judgement (below) |
| `rtx5090` | every expert at 262K (device-only) | `4G` | 5.47 GB at 1 GiB short | as 24 GB: no row separates them |

On the device-only classes the value matters only when a load offloads (a desktop holding several GB, a KV pool or a
context the user set). The 2% rule read literally at 1 GiB short returns 10,240 MiB, from the four-lane column alone,
whose scatter (5 GiB at +3%, 6-8 GiB at +11-15%) is several times the tolerance, so it cannot resolve the row. 4 GiB
is chosen: one lane and turns are within 2% from 3 GiB up, four lanes stay in their scatter from 4 GiB up and leave it
below (+23% at 3 GiB, +49% at 2 GiB), and host RAM holds 5.47 GB of experts instead of 12.13. It keeps the spec's
"a small LRU when little is missing" true. A byte value cannot follow the shortfall: the same 4 GiB at the 16 GB
cache costs +38/+52/+27% demand, so the safe alternative is the whole cache there too, at the whole pool's RAM.

Swaps: **not worth shipping on** for Qwen4-35B-A3B. At the defaults above they have nothing to do on 12 and 16 GB (nothing is
fixed) and at 1 GiB short with 4 GiB of LRU they change demand by -0.3/+5.3/-0.4% for 0.03-0.07 MB a token of
write-back, more than the demand they save. Where much is fixed they help but never reach the all-LRU cache, which
the defaults choose instead. Flash-Next's half of the swap verdict, and its rtx5090 split against today's 2 GiB pin,
are not done, by owner decision. Swaps have since left the spec and are not built: idea #915 keeps them, with these
numbers.

### Calibration or swapping

Observed (the variants above):

- **Both, in about equal parts.** In the decode's order, taken on the other half of the recording, the fixed part's cost
  at 16 GB goes from +5.4/+4.0/+0.2% to +0.3/+3.0/+2.4% at 0.5 GB (turns worse) and from +29.6/+41.0/+13.6% to
  +5.0/+13.5/+3.3% at 4 GB, at 12 GB from +10.2/+9.5/+8.7% to +4.9/+7.0/+3.7% at 0.5 GB: x1.123 to x1.042 at 16 GB,
  x1.487 to x1.232 at 12 GB. The rule changed alone (on every token, where the order's effect is on the halves) takes
  the calibration-fixed part from x1.146 to x1.066 at 16 GB and from x1.496 to x1.226 at 12 GB, about what the order
  does (more at 12 GB below 2 GB fixed, less at 16 GB from 2 GB); the two together, x0.985 at 16 GB and x1.122 at
  12 GB.
- **Today's rule ping-pongs; counted on misses it does not.** 87-97% of its swaps at 16 GB are undone within 4 checks, the fixed
  part's share of the selections moves by under half a point, and it runs at its cap writing back up to 0.21 MB a
  token. Counted on the demand misses alone (or with the prefetches a selection used), 0-2% are undone, it uses under
  half its cap at 16 GB and removes about twice what today's rule removes (x1.093 against x1.146; 16 GB at 4 GB:
  +4.0/+20.5/+8.3% against +17.8/+35.6/+18.7%) at about a third of its write-back. A margin does not cure it (k = 4: 86-96%
  undone, x1.139), nor do fewer checks or swaps (x1.156, x1.171).
- **Together, a fixed part costs no demand at 16 GB, but it costs copies.** The decode-ordered part swapped on misses:
  16 GB within 2% of the all-LRU demand in every protocol from 0.5 to 4 GB fixed (-2.1/-0.8/-1.4% to -4.1/+1.7/-2.3%),
  for copies +0.6/+2.7/+9.6% to +14.6/+14.5/+28.5% (x1.096 over the rows) and 0.01-0.08 MB a token of
  write-back; 12 GB -0.6/+2.1/+0.6% at 0.5 GB, +0.3/+5.1/+2.0% at 1 GB; 1 GiB short below the all-LRU cache from 4 GB
  fixed (-11.2/-8.4/-12.1% at its 4 GiB LRU).
- **At 12 GB a fixed part past 0.5 GB costs in any order**: in sample +4.9/+6.6/+3.6% at 1 GB, +12.6/+12.9/+8.2% at
  2 GB. One GiB short at four lanes still scatters (in sample +13.5% at 0.5 GB).

Inferred: the cost has two causes of about equal weight, the calibration's order (a wrong set) and a rule that
cannot correct it because it churns, from counting every prefetch as a reload: an LRU projection the lookahead keeps
copying gathers reloads without uses, is fixed, is then the least used fixed projection, and goes back at the next
check; a margin cannot tell those reloads from real ones. The hottest experts are not the best fixed set: with swaps
on misses the fixed part's share of the selections falls (16.8% to 14.5% at 16 GB, 0.5 GB) while its demand falls,
and the decode-ordered part with swaps goes below the in-sample order without them; swaps fix what the LRU keeps
losing, not what it already holds. The defaults above stand: they hold for the order a load has (the calibration's)
and nothing fixed needs no swap.

## Implications

- **#857's `auto`:** `rtx-16gb` and `rtx-12gb` Qwen4-35B-A3B `12G` (nothing fixed), `rtx-24gb` and `rtx5090` `4G`,
  in place of the provisional 8G/5G. On 12 and 16 GB host RAM stays the whole pool, as the spec expected for the small
  cards.
- **Swaps (not built, idea #915):** if they are built, the rule counts a projection's demand misses as its reloads,
  not every copy: today's rule churns (87-97% of its swaps undone within 4 checks) and loses to misses alone on every
  order replayed (x1.146 against x1.093 calibration-fixed, x1.065 against x1.016 decode-ordered); a margin, a longer
  period or one swap a check is not needed. Its cap is not what binds it: counted on misses it stays under half the cap at 16 GB.
- **A better fixed part is a ranking question too (#857).** The calibration's order serves its bytes' uniform share
  of the decode; the decode's own order, learned on half of the recording, serves 2-5 times as much on the other half
  and with swaps on misses makes a fixed part of up to 4 GB cost no demand at 16 GB (saving up to 4 GB of host RAM)
  while adding up to 29% of copies. Decode traffic is a better seed than the calibration's, not the set to hold:
  the swaps move the part off the hottest experts and gain by it. Whether that pays in time needs a served run; until one, the defaults stay. The
  recorder (`IGNIS_ROUTING_TRACE`) produces such counts; shipping them as a model's traffic is not in the spec.
- **12 GB at 1M** (2.89 GB, under #857's provisional 4 GiB floor): 88.4% hits and 43 MB of demand a token at one lane,
  81.1% and 69 MB at four, against 94.7%/19 MB at 256K.

## Limits and unknowns

- One recording, 37,067 tokens of one bench run's requests, drafting off; another workload can rank experts otherwise.
- The replay misses about half what the served 16 GB load did (98.9% against 99.3-99.5% hits): it orders splits, it
  does not predict tokens a second. No split was served.
- Turns' prompts replay decode routing (the recording holds no prompt routing); the four-lane life replays 23,232
  tokens of sequences cut to their group's shortest.
- The recorded lookahead was ranked by the recorder on the fp32 logits, where the served prefetch ranks their BF16
  values, a tie to the lower id: the two differ wherever two logits fall in one BF16 bucket, up to which expert holds
  the 16th place, so the replay's prefetch is not the served one at those ties. Spec #853's fix pass ranks the
  recorder as the prefetch does (BF16 values, a tie to the lower id, a NaN as -inf;
  `kernel/src/flash_next/routing_trace.h`, not yet run on the card). The traces here were not recorded again, and the
  LRU values above rest on them. They hold the ranked ids, not the logits, so the difference cannot be counted from
  them: likely small for the bytes a token (inferred: only ties inside a BF16 bucket move), not measured. Recording
  again is the owner's call.
- The 12 GB, 24 GB and short budgets use the 16 GB load's lines (4 lanes, a 2,048-token chunk) and today's staging
  ring; a ring sized on the non-resident projections (spec #853) gives each a larger cache. The replay sizes the
  ring the split's fixed part leaves but does not give the cache what it gives back, as a served load's plan does: on
  a split that fixes experts the replayed cache is short by that much. The 12 GB rows bracket the
  desktop's share between the 16 GB card's reserve and none.
- The device-only classes' default rests on one synthetic budget, 1 GiB short, replayed at 4 lanes undrafted.
  `rtx-24gb` (#862) and `rtx5090` give Qwen4-35B-A3B 8 lanes with the MTP head at 2 drafts: a widest step of 24 rows,
  whose LRU minimum (24 x (8 + 16) slots of each of the 8 classes, 2,642,411,520 bytes) is 2.6 GB of the 4 GiB both
  profiles give it, where four lanes undrafted already pay +12% at 4 GiB (the 1 GiB short table). The 4 GiB on both
  is a judgement, not the 2% rule's value (above): the owner's to keep or to raise.
- Why the calibration's hottest experts are not the decode's is not established (the calibration's prompts, prompt
  routing against decode routing, or this workload's own skew).
- Flash-Next: not replayed, by owner decision (`IGNIS_FLASH_NEXT_TRACES=<dir> IGNIS_REPLAY_STUDY=1 cargo test -p
  ignis-core --test expert_residency_lru_split -- --ignored lru_split_study` would run it).
- The decode order out of sample is learned on the other half of the same bench run: other tokens, the same kinds of
  request. Its halves differ (2 GB in sample serves 58.8% of one and 43.9% of the other); another workload, or
  decode counts from another run, may rank worse. On halves every life and every turn sequence is about half as long.
- Bytes, not time: write-back (to the host) and prefetch copies are counted, not timed, on a Gen 3 host; a fixed part
  that saves demand and adds copies may lose time where the copies are not hidden. Why the decode-ordered part adds
  copies is not established: at 16 GB, 4 GB fixed, swaps off, its turns copy +21.2% where the calibration-fixed
  part of the same LRU copies +14.8%, and swaps on misses add more.
- The rules changed one factor at a time from today's; a margin was not combined with misses alone. A used prefetch
  counts as a reload at its first use.
- NVFP4's projection sizes were not replayed: its reader and load lines are #842's, not on the branch that ran this.

## Follow-ups

- #857 places the defaults. Swaps are not built: idea #915 keeps them, counting demand misses as reloads if they are.
- A fixed part in the decode's order, swapped on misses, served at 16 GB: whether its saved demand outweighs its added
  copies in time (not in the spec).
- Flash-Next's split and swap verdict: not done, by owner decision.
