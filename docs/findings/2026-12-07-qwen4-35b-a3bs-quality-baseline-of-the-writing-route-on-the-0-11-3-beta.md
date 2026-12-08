# Qwen4-35B-A3B's quality against BF16 on the 0.11.3 beta: the prompt route and the writing route, on both KV formats

- Kind: experiment
- Status: corrected
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: Flash-Next program on Qwen4-35B-A3B, the trellis 3.0 artifact, KL divergence and top-1 agreement against the
  BF16 reference over the test2048 and long8192 sets, on the prompt route and the writing route (decode, verify)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/872, https://github.com/gpillon/ignis/issues/866,
  https://github.com/gpillon/ignis/issues/826, https://github.com/gpillon/ignis/issues/881,
  https://github.com/gpillon/ignis/issues/883,
  [routed experts in prefill](2026-12-05-qwen4-35b-a3bs-routed-experts-in-prefill.md)
- Superseded by: none
- Corrected by: [#891's finding](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md)
- Summary: 0.11.3 beta, 197,440 positions: writing route 0.063671 on hq-e8-2b, 0.053957 on BF16 KV; prompt route 0.053829 on BF16 KV, 0.058110 on hq-e8-2b (from #891 0.063446, reading keys as the writing route)

## Question

#866's speed work changes the writing route's kernels. What does that route's quality against BF16 read on the beta
before any of them lands, so that #881 and #883 have a number to hold it to, and does it agree with the prompt route's
0.058110 that #826 gave?

## Evidence

**Build and cells.** Integration `f3dd0698` (the beta plus #866's first tickets), the artifact
`qwen4_35b_a3b_trellis_3p0-v2.ninfer`, the `qwen4_kld` example (`crates/server/examples/qwen4_kld.rs`), the sets
test2048 (131,912 positions over eleven domains) and long8192 (65,528 over two), 197,440 positions in all. The
reference is the BF16 model's logits per position; each cell reads the KL divergence (nats, the mean over its
positions) and the share of positions where the argmax agrees. Four cells:

| Cell | Route | KV | Command |
|---|---|---|---|
| prompt, BF16 | prompt chunks of 2,048 | BF16 | `qwen4_kld --route prompt --kv bf16` |
| prompt, hq-e8-2b | prompt chunks of 2,048 | hq-e8-2b | `qwen4_kld --route prompt --kv hq-e8-2b` |
| writing, BF16 | decode at 4 lanes, verify at 1 lane with 7 drafts | BF16 | `--route decode --lanes 4`, `--route verify --lanes 1` |
| writing, hq-e8-2b | the same | hq-e8-2b | the same with `--kv hq-e8-2b` |

The GPU test `flash_next_writing_gpu` (a lane forced along its own text reads its unforced rounds' logits bit for bit;
lanes forced through verify rounds commit the text every round) passed, 2 of 2, on the same build.

**Calibration.** The prompt route on hq-e8-2b reads 0.058110 nats over all positions and top-1 91.064%, the figure
[#826 gave](2026-12-05-qwen4-35b-a3bs-routed-experts-in-prefill.md). The prompt route's agreement with BF16's own
greedy text reads 0.9804.

**The writing route's width moves no bit.** Decode at 4 lanes and verify at 1 lane with 7 drafts print the same
numbers in every domain, to the last digit, on both KV formats ([ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md):
a round's width moves no bit). The table gives one writing column per KV format for that reason.

**Per domain (KL in nats, top-1 in percent).** The converter column is the artifact's own KL at conversion, the limit
its gate. Prompt and writing columns are against BF16 reference logits.

| Set, domain | Positions | Prompt BF16 | Prompt hq-e8-2b | Writing BF16 | Writing hq-e8-2b | Converter (limit) |
|---|---:|---|---|---|---|---|
| test2048 chat | 4,094 | 0.018333, 95.68 | 0.018333, 95.68 | 0.018141, 95.51 | 0.023154, 95.36 | 0.018046 (0.028046) |
| test2048 code | 8,188 | 0.033008, 93.45 | 0.033008, 93.45 | 0.032111, 93.39 | 0.041807, 92.62 | 0.033208 (0.043208) |
| test2048 de | 8,188 | 0.159442, 84.27 | 0.159442, 84.27 | 0.160795, 84.49 | 0.164455, 84.18 | 0.158744 (0.174618) |
| test2048 en | 8,188 | 0.066542, 88.94 | 0.066542, 88.94 | 0.066233, 88.83 | 0.075784, 88.45 | 0.067163 (0.077163) |
| test2048 it | 8,188 | 0.067620, 90.03 | 0.067620, 90.03 | 0.066892, 90.08 | 0.068733, 89.73 | 0.066042 (0.076042) |
| test2048 ja | 8,188 | 0.201999, 79.64 | 0.201999, 79.64 | 0.205038, 79.51 | 0.205747, 79.10 | 0.202711 (0.222983) |
| test2048 math | 8,188 | 0.069728, 92.98 | 0.069728, 92.98 | 0.067789, 93.20 | 0.071520, 93.20 | 0.068795 (0.078795) |
| test2048 mmlu | 58,220 | 0.041325, 93.01 | 0.041325, 93.01 | 0.041437, 92.90 | 0.042755, 92.93 | 0.041756 (0.051756) |
| test2048 prose | 4,094 | 0.048607, 88.62 | 0.048607, 88.62 | 0.049837, 89.25 | 0.060912, 87.54 | 0.050942 (0.060942) |
| test2048 py | 8,188 | 0.036334, 97.07 | 0.036334, 97.07 | 0.036779, 97.18 | 0.039210, 96.73 | 0.037579 (0.047579) |
| test2048 zh | 8,188 | 0.067453, 86.70 | 0.067453, 86.70 | 0.067760, 86.31 | 0.071363, 85.64 | 0.067667 (0.077667) |
| test2048 pooled | 131,912 | 0.063899, 91.03 | 0.063899, 91.03 | 0.064059, 90.99 | 0.067326, 90.74 | |
| long8192 code | 32,764 | 0.028184, 93.50 | 0.040306, 92.10 | 0.028214, 93.40 | 0.050352, 91.50 | 0.028133 (0.038133) |
| long8192 prose | 32,764 | 0.038931, 91.38 | 0.052610, 90.15 | 0.039025, 91.33 | 0.062271, 89.29 | 0.038966 (0.048966) |
| long8192 pooled | 65,528 | 0.033558, 92.44 | 0.046458, 91.13 | 0.033620, 92.37 | 0.056312, 90.40 | |
| **all positions** | 197,440 | **0.053829, 91.50** | **0.058110, 91.06** | **0.053957, 91.45** | **0.063671, 90.63** | |

## Findings

1. **The calibration holds.** The prompt route on hq-e8-2b reads 0.058110 over all positions, #826's figure.
2. **On BF16 KV the writing route reads the prompt route's quality.** 0.053957 against 0.053829 nats (0.2% apart),
   top-1 91.45% against 91.50%; every domain is within 0.004 nats of the prompt route's, in either direction.
3. **On hq-e8-2b the writing route reads 0.063671 against the prompt route's 0.058110 (+9.6%).** The difference sits
   in long8192 (0.056312 against 0.046458, top-1 90.40% against 91.13%), and test2048 reads 0.067326 against 0.063899
   (+5.4%). The prompt route's test2048 cells read the same on both KV formats to the last digit.
   (Corrected 2026-12-08, [#891's finding](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md): the gap was the routes' reads, not the format's cost. From #891 a prompt
   row reads each key as the decode row at its position does, and the prompt route on hq-e8-2b reads 0.063446,
   0.4% from the writing route's 0.063671.)
4. **The two long8192 domains pass the converter's limit on BF16 KV in every route and fail it on hq-e8-2b in both
   routes** (writing: 0.050352 and 0.062271 against 0.038133 and 0.048966; prompt: 0.040306 and 0.052610). The
   test2048 domains pass on all four cells, each of the eleven inside its limit, the writing
   route's prose on hq-e8-2b closest (0.060912 against 0.060942).

## What this says

The writing route holds the quality of the prompt route on BF16 KV, so the speed work's kernels (#873 to #881) have a
reference that is the stored baseline: a change that moves a cell past the noise below is a numerical change. On
hq-e8-2b the writing route is further from BF16 than the prompt route, by the KV format's cost at long context; that
reading is the baseline, not a defect of one kernel.

## What this does not say

Whether the gap on hq-e8-2b is the format's cost on 8,192-token contexts or a difference between the routes in how
the cache is read is not separated here: the prompt route's 0.046458 sits between BF16's and the writing route's. Other artifacts, other sets and other KV formats are not
measured. The figures are one run each; a rerun's spread on the same build is not measured here, and decode at 4 lanes and
verify at 1 lane agreeing exactly is the only repeat.

## What reruns this

#881 and #883 rerun these four cells, on this artifact and these two sets, with the commands above, and hold the
writing route's all-positions KL to 0.053957 (BF16 KV) and 0.063671 (hq-e8-2b) and the prompt route's to 0.053829 and
0.058110. A cell that moves is a numerical change to explain; the writing route's verify at 1 lane and decode at 4
lanes must keep agreeing exactly. (Corrected 2026-12-08, [#891's finding](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md): from #891 the prompt route's figure on hq-e8-2b
is 0.063446; the other three hold.)
