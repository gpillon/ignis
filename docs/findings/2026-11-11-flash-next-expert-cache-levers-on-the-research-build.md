# Flash-Next's expert cache levers on the research build, on the RTX 5090: lending takes a 16 GB budget's decode bytes per token down 16% and rebalancing a 32 GB JSON answer up 51%, the greedy text unchanged

- Kind: experiment
- Status: current
- Observed: 2026-11-11
- Last verified: 2026-11-11
- Scope: core / Flash-Next expert residency: rebalancing the expert cache's split among its K-class pools and lending
  it the prefill staging ring, served on the research build of GitHub #580
- Topic: flash-next
- Related: [GitHub #781](https://github.com/gpillon/ignis/issues/781), [GitHub #580](https://github.com/gpillon/ignis/issues/580),
  [GitHub #526](https://github.com/gpillon/ignis/issues/526),
  [ADR 0107](../adr/0107-the-expert-cache-changes-shape-while-serving-inside-the-loads-reservations.md)
- Superseded by: none
- Summary: Research build, RTX 5090 on PCIe Gen 3: both levers take a 16 GB budget's decode from 199 to 162 MB a token, 53.6 to 61.2 tok/s at one lane; rebalancing takes a 32 GB JSON answer from 88.7 to 133.8 tok/s; greedy text unchanged.

## Question

Flash-Next's expert cache has two levers (spec #781): **rebalancing**, which
moves the cache's split among its K-class pools with the decode traffic, and
**lending**, which makes the prefill staging ring more slots of the cache
while no prefill runs and hands it back before each prefill and image encode.
What does each buy and cost on the RTX 5090, at a 16 GB card's budget and at
32 GB, before either is ported to main?

## Evidence

Every run is on the RTX 5090 of a PCIe Gen 3 x16 host (Windows), the machine
otherwise quiet, on the research build of GitHub #580: rebalancing is
`de02a484`, lending `2b200cdc`, lending after its reviews `cb1fcfa4`. The
commits' messages hold each run's detail; the 16 GB runs' raw records,
metrics scrapes and script are in the main checkout's `.scratch/526/`
(`ab.sh`, `ab/`, `summary-2026-12-01.md`).

**32 GB, two drafts (MTP), one lane, 2026-11-11.** Three greedy requests
served one after the other: a conversation, a 7,229-token JSON answer and
prose, the prose right after the JSON answer. Rebalancing alone against the
split made at load (`de02a484`, lending not yet built), and lending on and off
with rebalancing on in both arms (`2b200cdc`, on rebalancing as it stood
before its review):

| Arms, tok/s | Off | On |
|---|---|---|
| Rebalancing, conversation / JSON / prose | 120.5 / 88.7 / 119.2 | 120.2 / 133.8 / 111.9 |
| Lending, two drafts: conversation / JSON / prose | 115.2 / 137.7 / 114.0 | 129.0 / 156.4 / 121.7 |
| Lending, no drafting: conversation / JSON / prose | 108.1 / 108.3 / 109.2 | 111.0 / 115.3 / 110.9 |

- Rebalancing with no floor on the minimum gain decoded the JSON answer at
  139.4 tok/s.
- With two drafts, lending took the expert stall from 2.47 / 2.47 / 2.43 to
  1.73 / 1.65 / 1.90 ms a token.
- A request made one lend and one hand-back. The hand-back evicted about
  1,960 projections and copied 1.42-1.49 GB on the card, and the time to first
  token on the JSON prompt was 0.740 s against 0.735.
- The JSON text's sha256 was the same in every arm, and the committed-logits
  gate passed.

**16 GB budget, one lane, speculation off, 2026-12-01.** The research binary
(`ac347c7a`, which reports 0.10.0) at #526's settings: a budget of 14.672 GiB
(15,753,940,042 bytes), context 131,072, a prefill chunk and solo width of
2,048, a 130K-token KV pool, the cache allowed below its floor, a host margin
of 1 GiB and an empty config file. Each arm was a fresh launch measured by
`ignis-bench small-card` from the 0.11.2 release, two passes in reversed
order, with a metrics scrape before and after. Pooled decode is the three
decode sets' tokens over their decode time; the hit rate, bytes and stall are
the decode phase's:

| Arm | Pooled decode, tok/s (pass 1, pass 2, mean) | Decode hit rate | MB a token | Stall, ms a token | TTFT 8K / 64K, s |
|---|---|---|---|---|---|
| 0.11.2 release (one pass) | 47.8 | 78.9% | 199 | 12.7 | 4.43 / 38.6 |
| Both off | 53.2, 53.9, 53.6 | 78.9% | 199 | 12.5 | 4.2 / 37.2 |
| Rebalancing alone | 54.7, 54.9, 54.8 | 80.5% | 193 | 12.1 | 4.2 / 36.5 |
| Lending alone | 61.1, 56.9, 59.0 | 82.7% | 168 | 10.2 | 4.3 / 37.2 |
| Both on (the default) | 59.0, 63.3, 61.2 | 84.3% | 162 | 9.6-10.3 | 4.2 / 36.6 |

The hit rates and the bytes a token were the same in both passes.

**After a prefill, replayed on the CPU, 2026-12-03.** The policy model over
the study's proxy traces (`crates/core/tests/core_cpu/expert_residency_study_replay.rs`,
`with_lending_the_hit_rate_after_a_prefill_is_never_below_lending_off_s`:
decode, a 4,096-token prefill of other text, decode again): in 58 runs the
hit rate after the prefill with lending on was never below lending off's,
and the median run climbed back to its hit rate from before the prefill in 2
rounds lent against 17 never lent.

## Finding

Observed:

- At 16 GB lending is the lever: alone it takes the decode bytes a token from
  199 to 168 MB (-16%), rebalancing alone to 193 (-3%), both to 162 (-19%),
  and the hit rate from 78.9% to 84.3%.
- At 32 GB rebalancing matters where the traffic leaves the calibration's
  split: the JSON answer decodes 51% faster, a conversation the same.
- Traffic that changes costs the class it leaves while the split moves back:
  prose right after the JSON answer is 6-8% slower.
- Lending gains 6.8-13.6% at 32 GB with two drafts and 1.6-6.5% with none.
- Neither lever moves the time to first token beyond a few milliseconds, nor
  the greedy text.

Inferred:

- The bytes a token and the hit rates are deterministic, as both passes
  agree; the speed order between lending alone and both on (59.0 against
  61.2) lies inside the run-to-run spread of the passes.
- The decode stall is about 60% of a token at 16 GB on this link, so the
  bytes saved turn into speed nearly in proportion here; on a faster link the
  same bytes buy less time.

## Implications

- [ADR 0107](../adr/0107-the-expert-cache-changes-shape-while-serving-inside-the-loads-reservations.md)
  takes both levers on by default on a load whose experts stream, on this
  evidence.
- Spec #781's acceptance thresholds are set from these figures: at 16 GB
  bytes a token on at most 0.85 times off (0.81 here) and pooled decode at
  least 1.08 times (1.14 here).

## Limits and unknowns

- This is the research build, based on 0.10.0, with decode-round kernels and
  a round host side that main does not carry: its both-off arm is 12% faster
  than the 0.11.2 release at 16 GB. Its speeds are not the ported build's,
  which the acceptance run compares on against off by itself.
- One lane only: several lanes, and the inter-token latency of decoding lanes
  while long prompts prefill, are not measured here.
- The 32 GB lending rows ran on rebalancing before its review, and the
  commits do not say how many passes each 32 GB arm ran; the 16 GB arms are
  two passes each.
- The CPU replay is the study's proxy routing, not a served session.

## Follow-ups

- [The levers served on the RTX 5090 after spec #781](2026-12-04-the-expert-cache-levers-served-on-the-rtx-5090-after-spec-781.md):
  the acceptance run on the ported build, at 16 GB, at 32 GB and with several
  lanes (`g3`), and the default of `vram.expert_lend_after_rounds`.
- [GitHub #526](https://github.com/gpillon/ignis/issues/526): the same levers
  measured on a 16 GB card's own link.
