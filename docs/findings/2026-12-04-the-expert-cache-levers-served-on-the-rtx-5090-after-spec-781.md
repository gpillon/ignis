# Flash-Next's expert cache levers served on the RTX 5090 after spec #781: at a 16 GB budget decode is 16% faster over 19% fewer expert bytes, at 32 GB 13% faster, the greedy text, the VRAM plan and the inter-token latency unchanged, and lending starts right after a prefill

- Kind: experiment
- Status: current
- Observed: 2026-12-04
- Last verified: 2026-12-04
- Scope: core / Flash-Next expert residency: rebalancing and lending as main serves them (eaaccd47), levers on against
  off at a 16 GB budget and at 32 GB, and levers off against main before the port (3da7d60d)
- Topic: flash-next
- Related: [GitHub #781](https://github.com/gpillon/ignis/issues/781), [GitHub #788](https://github.com/gpillon/ignis/issues/788),
  [GitHub #526](https://github.com/gpillon/ignis/issues/526),
  [ADR 0107](../adr/0107-the-expert-cache-changes-shape-while-serving-inside-the-loads-reservations.md),
  [the levers on the research build](2026-11-11-flash-next-expert-cache-levers-on-the-research-build.md)
- Superseded by: none
- Summary: RTX 5090, PCIe Gen 3, served: both levers take a 16 GB budget's decode from 50.8 to 59.0 tok/s (195 to 158 MB a token) and 32 GB's from 110.2 to 124.5, same greedy text and VRAM plan; lending after 0 or 16 rounds is a tie, 0 kept.

## Question

Spec #781 ported the expert cache's two levers, rebalancing and lending, from the research build to main. Do they meet
the spec's thresholds as main serves them, does a load with both off behave as main did before the port, and does
lending start at the first decode round after a prefill or 16 rounds later (`vram.expert_lend_after_rounds`)?

## Evidence

**The builds.** Both report 0.11.2 and are release CUDA builds. The ported one is eaaccd47 (`ignis-server.exe` sha256
`45000066a5b9`), the baseline is 3da7d60d, the commit the port branched from (`55159e09d37e`).

**The runs.** `make bench-expert-cache MODEL=flash-next` with `EXPERT_CACHE_LOAD=16gb` and `32gb`, two passes each, on
the RTX 5090 of a PCIe Gen 3 x16 host (Windows). The host was short of RAM, so every load named
`--model-host-margin-bytes 0`; the tables' loads are otherwise the scenario's own. Each figure is the mean of the two
passes. Neither run raised a flag.

**16 GB budget, one lane, speculation off.**

| | Off | On | Ratio | Threshold |
|---|---|---|---|---|
| Expert bytes a decoded token | 195.1 MB | 158.4 MB | 0.812 | at most 0.85 |
| Pooled decode | 50.8 tok/s | 59.0 tok/s | 1.163 | at least 1.08 |
| Time to first token, 8K | 4,212 ms | 4,111 ms | 0.976 | within 3% |
| Time to first token, 64K | 36,874 ms | 35,854 ms | 0.972 | within 3% |

**32 GB, the `rtx5090` profile with MTP at two drafts.** The `g3` speeds are per request, not the lanes' total.

| | Off | On, lend after 0 | On, lend after 16 | Threshold, on against off |
|---|---|---|---|---|
| Pooled decode, one lane | 110.2 tok/s | 124.5 (1.129) | 122.9 (1.115) | at least 0.97 |
| Time to first token, 8K | 2,436 ms | 2,418 (0.993) | 2,418 (0.993) | within 3% |
| Time to first token, 64K | 19,670 ms | 19,520 (0.992) | 19,509 (0.992) | within 3% |
| `g3` inter-token latency p99 | 2,503.6 ms | 2,506.9 (1.001) | 2,506.5 (1.001) | at most 1.10 |
| `g3` C=1 | 91.9 tok/s | 97.4 (1.060) | 98.2 (1.068) | at least 0.97 |
| `g3` C=4, per request | 23.5 tok/s | 26.9 (1.143) | 26.0 (1.106) | at least 0.97 |

On both loads the greedy tokens are identical on and off. So are the VRAM plan's lines: at 32 GB the free VRAM moved
the budget by 12.6 MB between visits, which the expert cache line absorbed.

**Lending after 0 rounds or 16.** Three runs of the 32 GB load named a winner by the spec's rule, the lower `g3`
inter-token latency p99:

| Run | p99 at 0 / at 16 | Pooled decode at 0 / at 16 | Named |
|---|---|---|---|
| One pass, 2026-12-03 | 2,479.3 / 2,466.7 ms | 126.1 / 124.9 tok/s | 16 |
| Two passes, reduced host lines | 2,507.6 / 2,509.8 ms | 123.7 / 124.3 tok/s | 0 |
| Two passes, the table above | 2,506.9 / 2,506.5 ms | 124.5 / 122.9 tok/s | 16 |

**Levers off against the baseline, 16 GB, two passes each.** These two and the second run above also had reduced host
lines, alike on every arm: no KV-RAM arena, no retained host slots, 512 MB of n-gram hot rows.

| | Baseline | Ported, levers off |
|---|---|---|
| Pooled decode | 50.5 tok/s | 50.5 tok/s |
| Greedy tokens | | identical |
| VRAM plan's lines | | identical |
| The plan's expert cache | 7,382,366,490 bytes | 7,382,366,490 bytes |

**The 27B.** `ignis-bench g5-equivalence` on the baseline and on the ported build: the greedy tokens of the four
canaries (64 tokens each) are identical with speculation off and with DFlash2 at 7 drafts.

**A 16 GB card's own run (GitHub #526).** The research build on an RTX 5070 Ti 16 GB, PCIe 4.0 x16, levers on against
off: decode +6.7% coding, +11.4% agent and +9.6% long; the decode hit rate 78.9% to 84.3%; decode bytes -18.6%; the
expert stall -22.8%. That build planned about 0.20 GiB less expert cache than 0.11.0, beside a larger CUDA context.

**Scan resistance.** The gate is a CPU replay. After a prefill the hit rate with lending on was never below lending
off's, and the median run was back at its rate from before the prefill in 2 rounds lent against 17 never lent
([the research build's finding](2026-11-11-flash-next-expert-cache-levers-on-the-research-build.md), which also holds
the research measurements).

## Finding

Observed:

- Every on-against-off threshold of spec #781 is met, at 16 GB and at 32 GB.
- The bytes a token fall by 19% on this host and by 18.6% on the 16 GB card, two links and two builds.
- With both levers off, the ported build decodes at the baseline's speed, with its text and its VRAM plan, at 16 GB.
- 0 and 16 rounds are a tie: the p99 differs by 0.02% to 0.5% and the winner changes from run to run, as does the
  order of their pooled decode.

Inferred:

- The inter-token latency p99 of about 2.5 s is the prefill of a long prompt arriving beside the decoding lanes. The
  hand-back each chunk starts with does not show in it.

## Implications

- `vram.expert_lend_after_rounds` keeps its default of 0, the owner's choice on 2026-12-04 between two values the
  measurements do not separate
  ([ADR 0107](../adr/0107-the-expert-cache-changes-shape-while-serving-inside-the-loads-reservations.md)).
- Both values keep the p99 within the bound, so the rule "do not lend while a prompt is in the middle of its prefill"
  is not needed.

## Limits and unknowns

- The VRAM plan at 32 GB was not compared with the baseline's: on and off agree on the ported build, and the 16 GB
  plan is the baseline's.
- No committed-logits gate exists for the 27B; the greedy comparison above stands in for it.
- Two of the 27B's vision GPU tests, both in `crates/core/tests/vision_residency_gpu.rs`, were not run on the ported
  build.
- Two GPU tests did not load for lack of host RAM:
  `vision_crosses_a_switch_between_the_27b_and_flash_next_and_a_missing_companion_is_a_409` and
  `three_requests_generate_and_finish_on_three_lanes`.
- The 16 GB figures are a budget on the RTX 5090. The 16 GB card's own run is the research build's, not main's.

## Follow-ups

- [GitHub #526](https://github.com/gpillon/ignis/issues/526): the levers as released, on a 16 GB card.
