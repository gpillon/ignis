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
  [the pinned hot set measured on the 5090](2026-10-18-pinned-hot-set-measured-on-the-5090.md),
  [Qwen4-35B-A3B's expert residency step in its parts](2026-12-08-qwen4-35b-a3bs-expert-residency-step-in-its-parts-on-the-rtx-5090.md)
- Superseded by: none
- Summary: Replayed on 37,067 decode tokens recorded on the RTX 5090, Qwen4-35B-A3B's calibration-fixed part costs demand at 12 and 16 GB (0.45 GB: +2-5%): nothing fixed there, a 4 GiB LRU when 1 GiB is short; swaps stay off

## Question

Spec #853 splits an offloaded expert cache into a **fixed part** (the calibration-hottest whole experts, no copy in
host RAM) and an **LRU** (the rest, which keeps its host copy), sized by one field, `vram.expert_lru_bytes`, whose
`auto` value each card class's profile writes. For Qwen4-35B-A3B trellis:

1. Per card class, what do demand bytes and the hit rate per decoded token do as the LRU's share of the cache falls,
   and which LRU size is the class's default?
2. Do swaps (an LRU projection that keeps coming back takes the place of the coldest fixed one of its class, at
   rebalancing's checks) give less demand than the calibration-fixed part, and at what write-back?

Flash-Next's half of both questions (its rtx5090 split against today's 2 GiB pin, its swaps) is not answered here:
not done, by owner decision.

## Evidence

**The recording.** `IGNIS_ROUTING_TRACE` (#855 phase 2a) recorded every plain decode round's selection (top 8) and
the router lookahead's ranking (top 16) while `ignis-bench qwen4-compare` served the model on the RTX 5090
(2026-12-08, one start, drafting off, a device-only load with `IGNIS_FN_FIXED_SLOTS=0`): 40 recorded agent requests,
the bench's 8,192-token prompts and its short prompts, replies of up to 512 tokens, up to 4 requests at once. The
bench's timings of that run are void (builds ran beside it); only the routing is used. One file, 37,189 rows over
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
| 6144 MiB | 6.44 | 4.51 | 7.62 | 0.251 (-0%) / 0.214 (+15%) / 0.348 (+0%) | 99.90 / 99.93 / 99.87 | 1.971 (+0%) / 1.719 (+16%) / 2.446 (+0%) |
| 5120 MiB | 5.37 | 5.59 | 6.54 | 0.251 (-0%) / 0.192 (+3%) / 0.347 (+0%) | 99.90 / 99.93 / 99.87 | 1.970 (+0%) / 1.531 (+3%) / 2.445 (+0%) |
| 4096 MiB | 4.29 | 6.66 | 5.47 | 0.251 (-0%) / 0.209 (+12%) / 0.348 (+0%) | 99.90 / 99.93 / 99.87 | 1.971 (+0%) / 1.657 (+12%) / 2.458 (+1%) |
| 3072 MiB | 3.22 | 7.74 | 4.39 | 0.250 (-1%) / 0.228 (+23%) / 0.352 (+1%) | 99.90 / 99.91 / 99.87 | 1.973 (+0%) / 1.783 (+20%) / 2.484 (+2%) |
| 2048 MiB | 2.15 | 8.81 | 3.32 | 0.247 (-2%) / 0.278 (+49%) / 0.359 (+3%) | 99.90 / 99.89 / 99.87 | 1.969 (+0%) / 2.238 (+51%) / 2.544 (+4%) |
| 1024 MiB | 1.07 | 9.88 | 2.25 | 0.262 (+4%) / 0.397 (+113%) / 0.379 (+9%) | 99.90 / 99.84 / 99.86 | 2.170 (+10%) / 3.500 (+136%) / 2.737 (+12%) |
| 512 MiB | 0.54 | 10.42 | 1.71 | 0.368 (+46%) / 0.493 (+165%) / 0.475 (+37%) | 99.86 / 99.81 / 99.83 | 3.360 (+71%) / 5.212 (+252%) / 3.922 (+61%) |

**Swaps**, against the calibration-fixed part of the same split (demand on against off, the write-back per token,
the swaps against the rule's cap of 4 a check):

| budget, LRU asked | demand, 1 lane / 4 lanes / turns | write-back MB/token, 1 / 4 / turns | of the cap |
|---|--:|--:|--:|
| 16 GB, 8192 MiB | +2.1% / -1.7% / -2.5% | 0.185 / 0.063 / 0.122 | 73% / 97% / 75% |
| 16 GB, 4096 MiB | -4.4% / -3.1% / -1.5% | 0.147 / 0.038 / 0.093 | 100% / 100% / 99% |
| 16 GB, 2048 MiB | -10.8% / -4.4% / -7.1% | 0.147 / 0.037 / 0.167 | 100% / 100% / 99% |
| 12 GB at 256K, 4096 MiB | -4.4% / -2.9% / -2.9% | 0.218 / 0.047 / 0.213 | 100% / 100% / 98% |
| 12 GB at 256K, 512 MiB | -27.6% / -17.7% / -14.8% | 0.172 / 0.049 / 0.181 | 100% / 100% / 100% |
| 1 GiB short, 4096 MiB | -0.3% / +5.3% / -0.4% | 0.066 / 0.032 / 0.060 | 98% / 98% / 89% |

With nothing fixed a swap has nothing to demote: the study asserts that the runs with and without swaps count the
same there, and they do. The raw log is `.scratch/855c/study.log` of the worktree that ran it.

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
  all-LRU demand down to a 1.5 GiB LRU and turns down to 3 GiB; at four lanes the replay scatters (+3% at 5 GiB, +11-16% at 6-8
  GiB, +12% at 4 GiB, +23% at 3 GiB, +49% at 2 GiB) around a base ten times smaller than 16 GB's (0.186 against
  2.358 MB/token: +12% is 0.023 MB a token).
- **Swaps cut demand against the calibration-fixed part in most rows, never to the all-LRU cache's,** and the rule
  sits at 89-100% of its cap of 4 a check wherever 1.5 GB or more is fixed (73-97% at 0.45 GB): what they can recover is the cap's, not the swap's.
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
whose scatter (5 GiB at +3%, 6-8 GiB at +11-16%) is several times the tolerance, so it cannot resolve the row. 4 GiB
is chosen: one lane and turns are within 2% from 3 GiB up, four lanes stay in their scatter from 4 GiB up and leave it
below (+23% at 3 GiB, +49% at 2 GiB), and host RAM holds 5.47 GB of experts instead of 12.13. It keeps the spec's
"a small LRU when little is missing" true. A byte value cannot follow the shortfall: the same 4 GiB at the 16 GB
cache costs +38/+52/+27% demand, so the safe alternative is the whole cache there too, at the whole pool's RAM.

Swaps: **not shipped on** for Qwen4-35B-A3B. At the defaults above they have nothing to do on 12 and 16 GB (nothing is
fixed) and at 1 GiB short with 4 GiB of LRU they change demand by -0.3/+5.3/-0.4% for 0.03-0.07 MB a token of
write-back, more than the demand they save. Where much is fixed they help but never reach the all-LRU cache, which
the defaults choose instead. Flash-Next's half of the swap verdict, and its rtx5090 split against today's 2 GiB pin,
are not done, by owner decision; the spec ships swaps on only if both families win, so the field ships off either
way.

## Implications

- **#857's `auto`:** `rtx-16gb` and `rtx-12gb` Qwen4-35B-A3B `12G` (nothing fixed), `rtx-24gb` and `rtx5090` `4G`,
  in place of the provisional 8G/5G. On 12 and 16 GB host RAM stays the whole pool, as the spec expected for the small
  cards.
- **#859:** swaps ship off. The study's rule is cap-bound; a higher cap or a cheaper candidate test is #859's to try.
- **A better fixed part is a calibration question.** A fixed part taken from decode-like traffic would serve far more
  (48% of the selections in 2 GB here against 16%); the recorder can produce such counts. Not in the spec's scope.
- **12 GB at 1M** (2.89 GB, under #857's provisional 4 GiB floor): 88.4% hits and 43 MB of demand a token at one lane,
  81.1% and 69 MB at four, against 94.7%/19 MB at 256K.

## Limits and unknowns

- One recording, 37,067 tokens of one bench run's requests, drafting off; another workload can rank experts otherwise.
- The replay misses about half what the served 16 GB load did (98.9% against 99.3-99.5% hits): it orders splits, it
  does not predict tokens a second. No split was served.
- Turns' prompts replay decode routing (the recording holds no prompt routing); the four-lane life replays 23,232
  tokens of sequences cut to their group's shortest.
- The 12 GB, 24 GB and short budgets use the 16 GB load's lines (4 lanes, a 2,048-token chunk) and today's staging
  ring; a ring sized on the non-resident projections (spec #853) gives each a larger cache. The 12 GB rows bracket the
  desktop's share between the 16 GB card's reserve and none.
- The device-only classes' default rests on one synthetic budget, 1 GiB short, replayed at 4 lanes undrafted.
  `rtx-24gb` now gives Qwen4-35B-A3B 8 lanes with the MTP head at 2 drafts (#862): a widest step of 24 rows, whose
  LRU minimum (24 x (8 + 16) slots of each of the 8 classes, 2,642,411,520 bytes) is 2.6 GB of the 4 GiB.
- Why the calibration's hottest experts are not the decode's is not established (the calibration's prompts, prompt
  routing against decode routing, or this workload's own skew).
- Flash-Next: not replayed, by owner decision (`IGNIS_FLASH_NEXT_TRACES=<dir> cargo test -p ignis-core --test
  expert_residency_lru_split -- --ignored lru_split_study` would run it).

## Follow-ups

- #857 places the defaults; #859 builds swaps behind a field that ships off.
- Flash-Next's split and swap verdict: not done, by owner decision.
