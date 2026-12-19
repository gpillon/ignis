---
title: "How close each model is to its BF16"
description: "The KL divergence of each text model in the catalog against its own BF16 checkpoint, measured on an RTX 5090: the conditions, the limit it passed and the finding behind each figure."
sidebar:
  order: 17.5
---

A quantized artifact gives each next token a slightly different probability
than the BF16 checkpoint it was built from. The KL divergence (KLD) measures
that distance in nats, over the full vocabulary, averaged over every position
of a text: 0 is the BF16 model itself, and lower is closer. An artifact is
admitted on this number, measured in the load it serves and against its own
model's BF16 checkpoint
([ADR 0082](../../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md)).
A fine-tune or an abliterated model is scored against its own BF16, not the
base's.

This page gathers the figures for the text models of the
[catalog](../guides/models.md#the-catalog). Every figure was measured on an
RTX 5090. The smaller card classes were measured on the same card, held to
their budget.

## The 27B and its variants

Every row is teacher-forced on the same set: 16 windows of 4,096 tokens (6
code, 4 prose, 6 chat).

| Entry | KLD | Measured at | Passed | Finding |
|---|---:|---|---|---|
| `qwen3.8-27b` | 0.04916 | chunk 2,048, 524,288 tokens of context, BF16 exception weights | the NVFP4 layout's reference: its limit for a new artifact is 1.2 times this, 0.0590 | [The 2,048-token chunk](../../findings/2026-10-21-the-27b-prefill-chunk-at-2048.md) |
| `qwen3.8-27b`, at the shape the RTX 5090 served on 2026-11-18 | 0.05382 | chunk 2,048, 917,504 tokens, YaRN 3.5, FP8 exception weights | 1.0328 times BF16 exception weights at 786,432 tokens and YaRN 3 (0.05211); limit 1.05 | [FP8 exception weights at their served shape](../../findings/2026-11-18-the-27bs-fp8-exception-weights-at-their-served-shape-on-the-rtx-5090.md) |
| `qwen3.8-27b-16g` | 0.04034 | chunk 1,024, 16 GB budget, 262,144 tokens | 0.77 times the NVFP4's 0.05221 at chunk 1,024; limit 1.2 | [The 16 GB quality gates](../../findings/2026-10-24-27b-16gb-quality-gates.md) |
| `qwen3.8-27b-12g` | 0.04308 | chunk 512, 12 GB budget | 1.032 times the 16 GB artifact's 0.04177 at chunk 512; limit 0.05012 | [The 12 GB card class](../../findings/2026-11-15-the-12-gb-card-class-online-research.md) |
| `qwen3.8-27b-abliterated-16g` | 0.04088 | chunk 1,024, 16 GB budget, against the abliterated BF16 | limit 0.0484, 1.2 times the 16 GB artifact's 0.04034 | [The abliterated 16 GB artifact](../../findings/2026-10-30-27b-16gb-abliterated-gates.md) |
| `qwen3.8-27b-abliterated-12g` | 0.04275 | chunk 512, 12 GB budget, against the abliterated BF16 | limit 0.0517, 1.2 times the 12 GB artifact's 0.04308 | [The uncensored 12 GB artifact](../../findings/2026-11-20-the-uncensored-12-gb-artifacts-gate.md) |
| `swift-1.5-27b` | 0.05355 | chunk 2,048, as served, against Swift's BF16 | limit 0.0590 on the point estimate; the upper end of its 95% CI, 0.06023, is above it | [Swift 1.5 as NVFP4](../../findings/2026-11-03-swift-1-5-nvfp4-passes-the-27b-gates.md) |
| `swift-1.5-27b-16g` | 0.04255 | chunk 1,024, 16 GB budget, against Swift's BF16 | limit 0.0484, its whole 95% CI under it | [Swift 1.5 as a 16 GB artifact](../../findings/2026-11-03-swift-1-5-16gb-passes-the-27b-gates.md) |
| `qwen3.8-27b-abliterated` | not measured | | | [below](#not-measured) |

How to read the rows:

- **Compare at the same chunk.** The prefill chunk moves the figure: the NVFP4
  artifact reads 0.05221 at chunk 1,024 and 0.04916 at 2,048. The 16 GB
  artifact is closer to BF16 than the NVFP4 one at the same chunk (0.77 times
  at 1,024, 0.82 times at 2,048).
- **The long-context rope table costs KLD on short windows.** The BF16
  reference runs no YaRN over 4,096-token windows, so a wider table moves the
  figure on its own: BF16 exception weights read 2.8% higher at YaRN 3.5 than
  at YaRN 3. At one context and one table, FP8 exception weights read 1.0046
  times BF16.
- **A fine-tune's own BF16.** The cross terms that show the gate measured the
  fine-tune and not the base are on [Fine-tunes](../guides/fine-tunes.md) and
  [The uncensored variant](../guides/uncensored.md).
- **The point estimate decides** against the limit; each finding gives the
  confidence interval beside it.

## Flash-Next

`qwen3.8-flash-next` was scored per domain, on 2,048-token windows, with BF16
KV, on 2026-10-06. Every domain is under the limit its spec registered, and
the engine reads about what quantization alone costs
([Flash-Next on the 5090](../../findings/2026-10-06-flash-next-on-the-5090.md)):

| Domain | Engine | Quantization alone | Limit |
|---|---:|---:|---:|
| chat | 0.04798 | 0.04941 | 0.05941 |
| code | 0.10836 | 0.10743 | 0.11817 |
| de | 0.14323 | 0.14081 | 0.15489 |
| en | 0.09891 | 0.09840 | 0.10840 |
| it | 0.04592 | 0.04626 | 0.05626 |
| ja | 0.12257 | 0.12220 | 0.13442 |
| math | 0.04450 | 0.04554 | 0.05554 |
| mmlu | 0.11381 | 0.11637 | 0.12801 |
| prose | 0.15344 | 0.14970 | 0.16467 |
| py | 0.02595 | 0.02661 | 0.03661 |
| zh | 0.07115 | 0.07129 | 0.08129 |

On 8,192-token windows, through the sparse attention path: code 0.09008
(limit 0.10200), prose 0.11860 (limit 0.13084). The serving KV format,
hq-e8-2b, adds about 0.03 nats on the 8,192-token windows. These figures use
other windows and other domains than the 27B's, so the two tables do not
compare.

## Qwen4-35B-A3B

Both files were scored on the RTX 5090 with hq-e8-2b KV and a prefill chunk of
2,048 tokens, each on its
[default prompt products](../configuration/speed-options.md#the-default-set),
on 66 windows of 2,048 tokens in 11 domains and 8 windows of 8,192 tokens in 2.
Each position is read against the BF16 model's 64 most probable tokens, which
gives a lower bound of the figure over the full vocabulary.
A prompt's tokens and the tokens written after it take different routes, so
each has its figure: the prompt's over 197,440 positions, and the written
tokens' over 98,767, each window's first half read as a prompt and its second
half scored through the writing route
([the prompt's products at 8 bits](../../findings/2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md)):

| Entry | Written tokens | A prompt's tokens |
|---|---:|---:|
| `qwen4-35b-a3b-nvfp4` | 0.05356 | 0.07455 |
| `qwen4-35b-a3b-trellis-3bpw` | 0.06265 | 0.06446 |

The NVFP4 file is closer to BF16 where the model writes, 0.855 times the
trellis file's figure, and further where it reads, 1.157 times. The figures
are the measurement's legs with each piece switched on, not a run of the
shipped defaults, whose bits each piece's tests hold to those legs. They use
other windows than the 27B's and another measure, so the tables do not compare.

## At long context

The figures above are measured on windows of at most 8,192 tokens. Only the
27B's 32 GB artifact has been scored further: on 2026-09-24 its KV format,
hq-e8-2b, added 0.006 at 4K and 0.018 to 0.022 at 32K to 64K
([KLD against BF16](../../findings/2026-09-24-kld-against-bf16.md)). What the
KV format costs, and why, is on [KV at 9 KB a token](kv-in-bytes.md).

## Not measured

- **`qwen3.8-27b-abliterated`**, the 32 GB uncensored artifact: no KLD against
  the abliterated BF16 has been measured. Its 16 GB and 12 GB variants have
  been, in the table above.
- **Flash-Next on images**: no KLD against BF16 on image prompts
  ([Flash-Next's images, checked without the BF16 checkpoint](../../findings/2026-11-10-flash-next-images-checked-without-the-bf16-checkpoint.md)).
  Its figures above date from 2026-10-06 and use BF16 KV.
- **The 27B's variants past 4,096 tokens**: every row of the first table is a
  4,096-token window.
- **The image and speech entries** are not scored this way.

## Read more

- [How these numbers are made](how-we-measure.md): findings, registered gates and what a figure promises.
- [The 27B on a 16 GB card](sixteen-gb-cards.md): the 16 GB artifact's four gates.
- [The uncensored variant](../guides/uncensored.md) and [Fine-tunes](../guides/fine-tunes.md): the gates of each variant, with their cross terms.
