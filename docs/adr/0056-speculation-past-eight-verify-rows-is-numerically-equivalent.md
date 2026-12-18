---
status: accepted
---

# Speculation past 8 verify rows is numerically equivalent, not bit-exact

A Flash-Next verify round carries lanes x (drafts + 1) rows, within a budget (`spec.draft_rows`) that is 8 unless a
load names a wider one, and the widest (`spec.draft_rows`) for Qwen4-35B-A3B's MTP head where a round past 8 rows
reads its weights once (GitHub #986). Up to 8 rows every linear, mix and grouped GEMV takes its decode-phase GEMV route; past 8 they
take their tensor-core routes, whose reduction order differs, and the MoE runs its decode route in launches of 8 rows.
**A verify round past 8 rows is held numerically equivalent to speculation off, not to its text, on Flash-Next and on
Qwen4-35B-A3B. On Qwen4-35B-A3B a round of up to 8 rows has speculation off's bits, row for row; past them its dense
FP8 matrices and its mixes take all the round's rows in one launch (GitHub #983, #986), on RTX 30 and RTX 40 cards too, whose tensor cores sum in
fp32 at half rate: timed on both, the one launch still wins. A load may name fewer rows for a round to take that one
launch from (GitHub #987, `spec.draft_launch_rows`), and a card of compute capability 8.x does where no one names them:
on an RTX 3090, the one such card timed, the CUDA cores take a row at a time slower than the tensor cores take them
together. From those rows a round within 8 rows is held numerically equivalent too, not to speculation off's bits. And
the change is also held to the quality rule, the KL divergence against the BF16 reference.**

The seam MTP is held to at 8 rows, the near-tie rule (greedy spec-on's free-running text equals spec-off's, a
divergence passing only within one BF16 ulp on the prefill route, or, where that route reads the routed experts with
fewer bits than a round -- NVFP4 experts' 4-bit activations, trellis experts' 8-bit integer route (GitHub #940) -- on
speculation off's one-token rounds: `near_tie_route`), refuses wide rounds where 8 rows show no
divergence on the same prompts. But a flip at a near tie is permanent in a free-running text, so that rule measures where the
first near tie falls as much as how far the routes drift. Teacher-forced, the same tokens through both routes, the
default's own 8-row round already moves its logits from spec-off's one-token rounds, and the wide routes are the same
class of drift, about 1.5 times wider at the widest, not a new one
([finding](../findings/2026-10-18-flash-next-verify-rows-past-8.md)).

So past 8 rows a budget's rounds are held teacher-forced, spec-off's own greedy text forced through each whatever its
rows pick, so every row is compared: each row
within a tolerance in BF16 ulps of spec-off's row at the same text index, a pick moved only at a near tie, a bound of
its own and tighter than the tolerance; the mean log-probability within a bound of spec-off's, either way, over spec-off's
text and the rounds' own together, since a greedy text is its own route's likeliest, and over the budget's cells
together, one cell's rows being too few, with what each route loses on the other's text bounded too (GitHub #986); the
head's first-draft acceptance above a floor and, over the budget's cells together, within a band of the same prompts'
at 8 rows, either way (one cell's 50-180 first drafts are too few to judge a band once its texts part). What stays
exact at every width: the commit (a round commits its own rows' picks), the state after it (a rejected draft is a
draft never made), and the run itself (deterministic per budget). On Qwen4-35B-A3B a small share of a cell's rows may sit outside the
row rule (`QWEN4_ISOLATED_ROWS`): on its NVFP4 file another order of the sums makes about one row in a hundred jump,
another row with another kernel, while the median row, the text's likelihood and the KL divergence hold. The rules and
their constants, each with its measurement and its reason, are `crates/core/tests/support/logit_drift.rs`'s, which the tests of
`crates/core/tests/flash_next_speculative_gpu.rs` run.

## Considered Options

- **Launches of 8 rows wherever a route switches at 8**: each row then computes as in a round of 8. On Flash-Next a
  round of 8 is itself not bit-exact against spec-off, so the seam would still be the near-tie rule, and the dense
  weights are read once per 8 rows: rejected there until #826, it pays bandwidth for a seam that is a tolerance
  anyway. On Qwen4-35B-A3B, where a round of 8 rows is spec-off's row for row (below), they make a wider round exact
  too (`kVerifyLaunchRows`, GitHub #838), and they stay what runs where no kernel takes the rows at once: a six-bit
  load's dense matrices and mixes. As the rule for every product they lose: at 8 requests and
  32 rows the weights read again for every 8 rows cost more than the drafts gain
  ([finding](../findings/2026-12-17-qwen4-35b-a3bs-verify-rounds-past-8-rows-in-one-launch-a-product.md)).
- **Kernels wider than 8 tokens in the 8-token kernel's order**, the weights read once a round: bit-identical per row
  to a round of 8. Taken for Qwen4-35B-A3B's experts (`moe_nvfp4_verify.cu`, `moe_decode_verify.cu`), whose order the
  tensor cores keep.
  Rejected for the dense matrices: the 8-token kernel's order is its lanes' scalar sums, which no tensor-core product
  reproduces, so it would pay scalar arithmetic for a seam that is a tolerance on Flash-Next already.

## Consequences

- At a budget past 8, greedy output may differ from speculation off where two tokens are within the drift of each
  other, so by default on Qwen4-35B-A3B from two requests at once (one request's round stays within 8 rows); the guide
  says so beside `--spec-draft-rows`, where 8 keeps speculation off's text. On a card whose rounds take the one launch
  within 8 rows (`spec.draft_launch_rows`), one request's may differ so too, and the guide says so beside
  `--spec-draft-launch-rows`, whose default keeps speculation off's text there.
- A change of the bits of a Qwen4-35B-A3B round past 8 rows re-reads the KL divergence on the verify route
  (`qwen4_kld --route verify`, 8 lanes of 4 columns at 32 rows): within ADR 0082's bound of the launches of 8, over the whole
  set.
- The near-tie rule stays the oracle up to 8 rows, on Qwen4-35B-A3B below the rows a load's rounds take the one launch
  from. Flash-Next keeps 8 rows by default and in every profile: on the RTX
  PRO 6000, whose measurement was to decide it, every budget past 8 loses to 8
  ([finding](../findings/2026-10-18-verify-rows-on-the-rtx-pro-6000.md)). Qwen4-35B-A3B's MTP head takes the widest by default
  where its wide rounds run in one launch a product, on the served gain and the KL divergence
  ([finding](../findings/2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md)).
- The constants are measured on the RTX 5090 with the tests' prompts. The tolerance is the next power of two above
  the wide budgets' widest drift, a margin of only 1.1 times, kept that tight because the discriminator is close: a
  row read on another context, what a row from the wrong lane or position looks like, mostly sits past it and much
  less often past a looser bound. A change of the wide routes (a new GEMM tiling, the wider GEMV kernels above) or
  another card re-measures them, the RTX PRO 6000 first, before a profile takes a budget past 8. So does the band's
  reading over a budget's cells together: before a profile or a default takes a budget past 8 rows, the wide budgets are
  measured on many more drafts, since no profile uses more than 8 today and one cell's 50 to 180 drafts are too few for a
  band of 0.1 (two cells differ by about 0.07 of standard error).
- The owner decided the equivalence and asked that acceptance stay within a band. The moved pick's own bound and the
  band's width were set afterwards by the review, from the measured data: the owner's text allowed a moved pick at a
  near tie within the logit tolerance, and the review's bound is stricter.
- The rows come from a measurement's copy of the round's logits (`ignis_decode_options::out_logits`, appended by
  ADR 0016's rule), not a readout: the round still samples. No serving path sets it, and the 27B and a round with a
  permitted set refuse it, each by name.
- The near-tie rule at 8 rows is one BF16 ulp on Flash-Next and 16 on Qwen4-35B-A3B, where a free-running text parted
  at a gap of 3 (GitHub #806): its rounds' logits sit a median of 7-10 ulps from speculation off's, as Flash-Next's do,
  and the wider one is the near tie a moved pick is held to past 8 rows.
- Up to 8 rows, in a round of fewer rows than the load's one launch takes (`spec.draft_launch_rows`: every round
  within 8 rows by default), a Qwen4-35B-A3B row is its one-row call's whatever its round carries: the sparse attention splits a
  round's rows as one-row calls (`sparse::kOneRowSplitRows`, GitHub #831), and under hq-e8-2b a row reads its round's
  earlier columns as the residual ring returns them to the one-row call at its position and ends its residual window
  there (`sparse::HqSource`, GitHub #838). So such rounds commit speculation off's greedy text and leave its state, in
  both KV formats. From the one launch's rows on the attention and the experts still work row by row, and the dense route gives a row
  the same bits at any width, in any place and beside any rows (`ignis_fp8_linear_verify`): on the
  same state a row has one of two values, its one-row call's or the wide route's, never one of its round's shape,
  and the run stays deterministic. A load whose rounds take the one launch within 8 rows has a third: in a round of 2
  to 4 rows the mix before the MoE keeps the decode route, its pending inject folded into that launch (GitHub #823),
  beside dense products of the wide route. Where only the launches of 8 run, a row past 8 rows is speculation off's too. Flash-Next's split and
  fresh rows follow the round until #826; the 27B does not run that attention.
- The rest of these bounds are Flash-Next's. The method, a round past 8 rows held teacher-forced, row by row, reaches
  the 27B's DFlash2 round past 8 columns a lane, whose reference is its base round rather than speculation off and whose bounds
  are its own (ADR 0104): on that model the base round itself already sits past these.
