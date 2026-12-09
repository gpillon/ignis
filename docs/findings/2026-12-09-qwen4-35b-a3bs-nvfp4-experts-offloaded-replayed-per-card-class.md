# Qwen4-35B-A3B's NVFP4 experts offloaded, replayed per card class against its trellis experts

- Kind: experiment
- Status: current
- Observed: 2026-12-09
- Last verified: 2026-12-09
- Scope: core / expert residency: Qwen4-35B-A3B's NVFP4 file with its experts offloaded (#864), the expert cache's
  LRU and fixed part at the 12, 16 and 24 GB classes' budgets and the rtx5090 profile's, replayed on the CPU by the
  policy model on the decode routing recorded on the RTX 5090, against the trellis file's replay
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/864, https://github.com/gpillon/ignis/issues/853,
  https://github.com/gpillon/ignis/issues/865,
  [ADR 0108](../adr/0108-qwen4-35b-a3bs-experts-are-trellis-at-3-bits-on-every-card-and-nvfp4-in-a-second-file-on-blackwell-cards-of-32-gb-and-more.md), which records each card's file,
  [the trellis file's split replayed](2026-12-08-qwen4-35b-a3bs-expert-cache-split-replayed-on-its-recorded-routing.md),
  [the NVFP4 file served on the RTX 5090](2026-12-08-qwen4-35b-a3bs-nvfp4-file-served-on-the-rtx-5090-against-the-trellis-file.md)
- Superseded by: none
- Summary: Replayed on 37,067 recorded decode tokens, offloaded NVFP4 experts miss 3x trellis's bytes at 12 GB and 8-11x at 16 GB; their LRU is the whole cache, and at 24 GB the profile's 4 GiB costs +49-214% demand

## Question

From #864 an NVFP4 load offloads its experts as a trellis one does: a fixed part and an LRU in the cache, every
expert outside the fixed part in pinned host RAM. The NVFP4 experts take 18,124,636,160 bytes (a gate/up record of
1,179,904 bytes and a down one of 590,080, 10,240 of each) against trellis's 12,130,058,240, and the same budget
leaves their cache a little less room (the staging ring is two layers of their larger records). Per card class:

1. How much of the decode does the NVFP4 cache miss, against the trellis cache of the same budget?
2. Which LRU size does #855's rule give the NVFP4 file, and does the profiles' value, chosen for trellis, fit it?

The served comparison of the two files per class, #811's command (`make bench-qwen4-compare`) at each budget, is not
in this finding: it was held at the time of writing.

## Evidence

**The replay.** `crates/core/tests/qwen4_routing_replay.rs`, `qwen4_nvfp4_replay_study` (338 s on 3 threads), on the
recording and with the policy, the split and the protocols of
[the trellis file's study](2026-12-08-qwen4-35b-a3bs-expert-cache-split-replayed-on-its-recorded-routing.md): the
same 97 sequences, 37,067 tokens, the served levers, the fixed part whole experts in calibration order (the NVFP4
file's dense weights, router and calibration traffic are the trellis file's, byte for byte), one life at 1 and 4
lanes and turns at 1 lane, swaps off. Only the catalog changes: the NVFP4 records' sizes, in NVFP4's two classes.

```
IGNIS_QWEN4_TRACES=<trellis model dir>/routing-traces IGNIS_REPLAY_STUDY=1 IGNIS_REPLAY_THREADS=3 \
  cargo test -p ignis-core --test qwen4_routing_replay -- --ignored --nocapture qwen4_nvfp4_replay_study
```

**Budgets.** The cache each budget's plan leaves beside the 16 GB load's logged lines (4 lanes, a 2,048-token chunk)
with the NVFP4 catalog: 12 GB at 256K tokens, 4.44 GB (trellis: 4.74); 16 GB at 512K, 8.73 GB (9.03); 24 GB at 1M,
15.48 GB of the 18.12 (trellis: every expert, device-only); 1 GiB short of every expert, 17.05 GB; and the rtx5090
profile's lines as #854 logged them (8 lanes, undrafted) at 1M, every expert (device-only). The served rtx5090 load,
with its MTP head and vision, lowers its context to 983,040 tokens to hold every expert at priority 0
([served](2026-12-08-qwen4-35b-a3bs-nvfp4-file-served-on-the-rtx-5090-against-the-trellis-file.md)).
The 4.44 GB cache is above the family's floor, 4 GiB then (3.5 GiB since #863); the CPU test `qwen4_nvfp4_load`
plans the same three classes and is refused only below that floor.

**The matrix.** Demand MB a decoded token, 1 lane / 4 lanes / turns, in brackets against the all-LRU cache of the
same budget; hit %; the host pool, every NVFP4 record outside the fixed part.

| budget | LRU asked | fixed GB | host pool GB | demand MB/token | hit %, 1 / 4 / turns | copies MB/token |
|---|---|--:|--:|--:|--:|--:|
| 12 GB, 4.44 GB cache | all | 0.00 | 18.12 | 59.40 / 91.99 / 60.48 | 89.53 / 83.41 / 89.33 | 81.39 / 120.75 / 82.53 |
| | 4096 MiB | 0.15 | 17.98 | 60.82 (+2.4%) / 94.42 (+2.6%) / 61.87 (+2.3%) | 89.26 / 83.34 / 89.12 | 82.94 / 123.18 / 83.96 |
| 16 GB, 8.73 GB cache | all | 0.00 | 18.12 | 16.33 / 24.84 / 17.96 | 97.03 / 95.57 / 96.85 | 31.61 / 53.11 / 32.16 |
| | 8192 MiB | 0.15 | 17.98 | 16.50 (+1.0%) / 25.34 (+2.0%) / 18.19 (+1.3%) | 97.04 / 95.62 / 96.81 | 31.54 / 53.66 / 32.57 |
| | 4096 MiB | 4.44 | 13.69 | 26.36 (+61%) / 38.35 (+54%) / 28.10 (+56%) | 95.20 / 93.29 / 94.95 | 45.35 / 67.04 / 47.12 |
| 24 GB, 15.48 GB cache | all | 0.00 | 18.12 | 0.624 / 0.571 / 1.169 | 99.88 / 99.90 / 99.81 | 2.31 / 4.18 / 2.31 |
| | 10240 MiB | 4.74 | 13.38 | 0.815 (+31%) / 0.847 (+48%) / 1.312 (+12%) | 99.84 / 99.84 / 99.79 | 2.94 / 6.13 / 2.82 |
| | 4096 MiB | 11.18 | 6.94 | 1.365 (+119%) / 1.791 (+214%) / 1.744 (+49%) | 99.74 / 99.68 / 99.69 | 4.74 / 12.30 / 4.97 |
| 1 GiB short, 17.05 GB cache | all | 0.00 | 18.12 | 0.025 / 0.009 / 0.222 | 99.996 / 99.998 / 99.966 | 0.07 / 0.08 / 0.48 |
| | 4096 MiB | 12.76 | 5.37 | 0.144 / 0.136 / 0.275 | 99.98 / 99.98 / 99.96 | 0.41 / 1.15 / 0.62 |

The trellis file's all-LRU rows, from its study: 12 GB at 256K, 19.22 / 30.03 / 19.96 MB a token (hits 94.67 /
91.59 / 94.48%, copies 53.11 / 61.55 / 53.69); 16 GB, 1.765 / 2.358 / 2.288 (99.47 / 99.29 / 99.31%, copies 9.81 /
15.30 / 11.35); 24 GB at 1M, device-only.

## Finding

Observed:

- **The NVFP4 cache misses several times trellis's bytes.** All-LRU, 12 GB demands 3.1x trellis's at every protocol
  (59.4 against 19.2 MB a token at one lane) and 16 GB 8-11x (16.3 against 1.77); copies, demand and prefetch, are
  1.5-2x and 2.8-3.5x. The cache holds 25% and 48% of the NVFP4 experts at 12 and 16 GB, against trellis's 39% and 74%.
- **At 24 GB the NVFP4 file offloads where the trellis file does not.** Its cache holds 85% of the experts and the
  decode misses 0.6-1.2 MB a token, a quarter to a half of the trellis file's 16 GB demand.
- **A fixed part passes #855's rule only at its smallest, at 16 GB.** There 0.15 GB fixed (8 GiB of LRU) costs
  +1.0 / +2.0 / +1.3%, at the rule's edge; at 12 GB the same 0.15 GB costs +2.3-2.6%, and at 24 GB and 1 GiB short
  the smallest the grid fixes costs more still.

Inferred, the LRU per class for the NVFP4 file (the trellis file's criterion):

| class | NVFP4 cache | the rule's LRU | the profile's (`qwen435ba3b`) | what the profile's costs |
|---|--:|---|---|---|
| `rtx-12gb` | 4.44 GB | the whole cache | `12G`, past the cache: nothing fixed | nothing |
| `rtx-16gb` | 8.73 GB | 8 GiB, at the rule's edge; the whole cache | `12G`, nothing fixed | nothing |
| `rtx-24gb` | 15.48 GB at 1M | the whole cache, 17 GiB or more | `4G`: 11.18 GB fixed | demand +49-214%, 0.6-1.2 MB a token more; host RAM 6.94 GB of experts instead of 18.12 |
| `rtx5090` | every expert (device-only at priority 0) | the whole cache where it offloads | `4G` | 1 GiB short: 0.05-0.13 MB a token more |

The `vram.expert_lru_bytes` field is per model family, not per expert format, so one value serves both files of a
class. On `rtx-12gb` and `rtx-16gb` the profiles' `12G` already gives the NVFP4 file its whole cache. On `rtx-24gb`
the trellis file is device-only at 1M and the value matters to it only when something else holds the card, while
the NVFP4 file always offloads there: `4G` keeps 11.2 GB less of the NVFP4 experts in pinned host RAM at 0.6-1.2 MB a
token more of demand (2.4-8.1 MB more of copies). The family name answers with the NVFP4 file on a Blackwell card of
32 GB or more (ADR 0108); which file it answers with on a Blackwell card below 32 GB is the owner's choice (#865),
with the served table.

## Implications

- An NVFP4 load at 12 or 16 GB reads several times more expert bytes over the bus a token than the trellis load of
  the same card; the served comparison prices them in tokens a second.
- If the owner makes NVFP4 a class's default where it offloads (24 GB), its LRU wants the whole cache, which the
  family-wide field cannot give it without moving the trellis file's value too: a value per expert format, or the
  host RAM `4G` saves taken as the price.

## Limits and unknowns

- A replay ranks splits and gives bytes, not tokens a second; its misses run about half the served load's (the
  trellis study's anchor).
- Every budget but the rtx5090 one uses the 16 GB load's lines (4 lanes, no drafting). `rtx-24gb` serves 8 lanes
  with the MTP head at 2 drafts, a widest step of 24 rows, whose LRU minimum is larger and whose lines leave a
  different cache; the rtx5090 row's lines are undrafted, which is why they hold every expert at 1M.
- The recording is the trellis file's decode routing. The NVFP4 experts' outputs differ slightly, so their routing
  would too; the replay assumes the same selections.
- Prompts replay decode routing, as in the trellis study.

## Follow-ups

- The served table per class, trellis against NVFP4 (#864): first token at 8,192 and 65,536 tokens, writing at 1
  and 4 requests, host RAM pinned.
- #865: the default file on a Blackwell card below 32 GB, the owner's choice once the served table has both files
  there.
