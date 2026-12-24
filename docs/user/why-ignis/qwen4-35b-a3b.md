---
title: "Qwen4-35B-A3B, the fast one"
description: "A 35B mixture of experts with 3B active, every expert in VRAM on a 24 or 32 GB card and its own MTP head drafting up to seven tokens a round: 1,025 tok/s on an RTX 5090, and a file for every RTX card from 12 GB up."
sidebar:
  order: 1.5
---

Qwen4-35B-A3B is a 35B-parameter mixture of experts with 3B active on a token,
trained for a context of 1,048,576 tokens, that reads images and calls tools.
On an RTX 5090 ignis keeps every expert in VRAM and the model's own MTP head
drafts up to seven tokens a round: one request writes structured text at
**1,025 tok/s** and recorded agent requests at **832**, and a cold
65,536-token prompt gives its first token in **2.13 s**. The same model loads
on every RTX card from the RTX 30 series on, from 12 GB up:
`ignis-server --model-id qwen4-35b-a3b` picks the file made for the card.

## How it works

**Experts that fit.** Its architecture is Flash-Next's at smaller sizes: a
router picks a few small experts for each token, so only 3B parameters work on
it. In a trellis code at 3 bits per weight on average its experts take
12.1 GB, which a 24 or 32 GB card holds whole. They are read from the file
straight into VRAM, none has a copy in host RAM, and no layer looks its
experts up while it serves
([Models and artifacts](../concepts/models-and-artifacts.md#qwen4-35b-a3b)).

**Two files, one name.** The NVFP4 file holds the experts in 4-bit floating
point, as the published checkpoint stores them, and runs them on a Blackwell
card's tensor cores; the trellis file holds them at 3 bits per weight and
loads on every card from 12 GB up. Everything else is the same in both, byte
for byte. `qwen4-35b-a3b` is the family's name, and it answers with the
card's file: the NVFP4 one on a Blackwell card of 32 GB or more, the trellis
one on every other, where it writes faster
([which file it loads](../concepts/models-and-artifacts.md#which-file-qwen4-35b-a3b-loads)).

**A drafter inside the file.** The model's MTP head is a part of its `.ignis`
file. Every built-in profile lets it draft up to seven tokens a round, as many
as pay, and the model verifies them in the same pass, so the text stays the
model's own. On a request that samples, the head draws its drafts and each is
taken with the probability that keeps the model's distribution
([MTP, for Qwen4-35B-A3B](../concepts/speculative-decoding.md#mtp-for-qwen4-35b-a3b)).
A DFlash2 drafter is in the file too, opt-in
([its two drafters](../concepts/speculative-decoding.md#qwen4-35b-a3bs-two-drafters)).

**A prompt read at 8 bits.** Where the quality rule allows, a prompt's
products run on the 8-bit tensor cores: the trellis file's experts on integers,
on RTX 30, 40 and 50 cards, and on a Blackwell card the hyper-connection mixes
on FP8, with the dense matrices and the shared expert on the NVFP4 file.
Writing keeps its precision
([the default set](../configuration/speed-options.md#the-default-set)).

**Small cards keep the context.** On a 16 or 12 GB card the profile keeps the
context, 524,288 and 262,144 tokens on four lanes with the MTP head, and the
expert cache takes what the VRAM plan leaves. The experts it does not hold
stay in pinned host RAM and cross to the card when a token needs them
([on each card class](../concepts/models-and-artifacts.md#qwen4-35b-a3b-on-each-card-class)).

## The numbers

On one RTX 5090: the NVFP4 file, hq-e8-2b KV, the MTP head. Structured text is
greedy, conversation and prose sampled at temperature 0.6; every prompt is
real text.

| Figure | Measured on | Source |
|---|---|---|
| **1,025 tok/s** structured text, **563** conversation, **433** free prose | RTX 5090, one request at a time | [The round's launches overlapped](../../findings/2026-12-16-qwen4-35b-a3bs-nvfp4-experts-start-under-the-router-programmatic-dependents-from-the-mix-on.md) |
| **832 tok/s** recorded agent requests at temperature 0, **763** at temperature 1 | same | same |
| From 0.12.2, a JSON answer held to its schema at **0.978** of the speed of the same question answered free (557.2 against 570.0 tok/s), the requests beside it keeping their drafts | RTX 5090, one request, `make bench-structured` | [Structured output with its drafts kept](../../findings/2026-12-22-qwen4-35b-a3b-holds-an-answer-to-its-schema-with-its-drafts-kept.md) |
| From 0.12.2, a tool's call held to its schema at **1.00** of the speed of the same call free beside three other requests, every call of a 75-request agent corpus valid on both files with either drafter | RTX 5090, `make bench-structured` and the held tools GPU leg | [Held tools between its call tokens](../../findings/2026-12-22-qwen4-35b-a3b-holds-a-tools-call-between-its-two-call-tokens.md) |
| **1,981 tok/s** writing code for eight requests at once, 1,502 for four, 1,173 for two | RTX 5090, all requests together | [32 rows a round](../../findings/2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md) |
| First token of a cold prompt: **0.29 s** at 8,192 tokens, **2.13 s** at 65,536 (28,600 and 30,700 tok/s) | RTX 5090, every prompt cold | [The prompt read in 0.12.0](../../findings/2026-12-12-qwen4-35b-a3b-prompt-read-before-and-after-954.md) |
| First token of a cold 254,000-token prompt: **9.2 s** | same, under the profiler | same |
| First token of an agent request: 0.91 s cold, **0.12 s** with its prompt reused | same | same |
| KL divergence from BF16: **0.054** on written tokens, 0.075 on a prompt's | RTX 5090, the NVFP4 file on its default prompt products | [The prompt's products at 8 bits](../../findings/2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md), [How close each model is to its BF16](kld-against-bf16.md#qwen4-35b-a3b) |

The trellis file, on cards of each class:

| Card | Writing code, one request | Four at once | Eight at once | First token, 65,536-token prompt |
|---|---:|---:|---:|---:|
| RTX 4090, 24 GB | not measured | 630 tok/s | **870 tok/s** | not measured |
| RTX 3090, 24 GB | **167 tok/s** | 450 tok/s | **604 tok/s** | 11.3 s |
| RTX 5080, 16 GB | **311 tok/s** | 405 tok/s | – | 8.1 s |
| RTX 5070 Ti, 16 GB | **391 tok/s** | 374 tok/s | – | not measured |
| RTX 5060 Ti, 16 GB, PCIe 4.0 x8 | **161 tok/s** | 188 tok/s | – | 18.1 s |
| RTX 5070, 12 GB | **205 tok/s** | 246 tok/s | – | 12.6 s |
| RTX 3060, 12 GB | **96 tok/s** | 98 tok/s | – | not measured |

All requests' tokens together. The 12 and 16 GB profiles decode four requests at
once. The cards were not all read on the same build:

- **RTX 4090 and RTX 3090**: answers of 900 tokens about source files, greedy,
  at a context of 131,072 tokens ([finding](../../findings/2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md),
  [finding](../../findings/2026-12-18-on-an-rtx-3090-a-qwen4-35b-a3b-verify-round-within-8-rows-is-faster-in-one-launch.md)).
  The RTX 3090's first token is with every piece of the prompt on INT8, its
  default; a 16K prompt's comes in **2.60 s**
  ([finding](../../findings/2026-12-15-qwen4-35b-a3b-on-an-rtx-3090-with-every-int8-prompt-piece-rotated-and-the-dense-copies-made-by-each-call-the-first-token-47-percent-sooner-the-writing-held.md)).
- **RTX 5070 Ti and RTX 3060**: drafting up to seven tokens, their profiles'
  default ([finding](../../findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
- **RTX 5080, RTX 5070 and RTX 5060 Ti**: from before that, at two drafts, and
  before 0.12.0's faster prompt read
  ([finding](../../findings/2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md)).

## See it, control it

- **Start it**: `ignis-server --model-id qwen4-35b-a3b` fetches the card's
  file when it is not on disk and serves it with the card's profile
  ([Get a model](../guides/models.md)). `--model-id qwen4-35b-a3b-trellis-3bpw`
  names the trellis file on a card where the name answers with the NVFP4 one.
- **Its own settings**: a flag, an env var or a config section named
  `qwen435ba3b` sets a field for this model alone
  ([per model](../configuration/index.md)).
- **The drafter**: [`spec.backend`](../reference/configuration.md#specbackend)
  (`--qwen435ba3b-spec-backend dflash2` drafts with DFlash2) and
  [`spec.draft_tokens`](../reference/configuration.md#specdraft_tokens).
- **The prompt's routes**: the load's `ignis.runtime.prompt_routes` line names
  what a prompt runs on, and [speed options](../configuration/speed-options.md)
  says what each piece costs and gives.
- **Memory**: the start prints [the VRAM plan](../concepts/vram-plan.md), and
  [host RAM](../configuration/host-ram.md#host-ram-for-qwen4-35b-a3b) says
  what a 16 or 12 GB card asks of the host.
- **Playground**: the [Monitor](../playground/monitor.md) and the
  [Server view](../playground/server.md).

## Limits

- From 0.12.2 it serves [structured output](../api/structured-output.md)
  and [strict tools](../api/structured-output.md#held-tools-strict-true), its
  calls held in the form it writes them in, which 0.12.1 refuses. A video
  part is refused ([what it answers](../concepts/models-and-artifacts.md#qwen4-35b-a3b)).
- From 0.12.2 it answers [`/v1/decide`](../api/decide.md#which-models-answer),
  a `point` from its attention heads on an image of at least 4,096 or 6,400
  image cells, by file, and on a smaller one, from 2,040 or 2,304 cells, that
  the server enlarges for them
  ([pointing from the heads](../api/decide.md#pointing-from-the-heads-on-qwen4-35b-a3b)),
  and by the digit chain on one smaller still, and a
  [`locate`](../api/decide.md#a-locate-on-qwen4-35b-a3b) over logs and
  records, by file; a `box` read off the heads stays the 27B's.
- The 1,048,576-token context is a 24 or 32 GB card's. A 16 GB card serves
  524,288 tokens and a 12 GB one 262,144.
- Below 24 GB part of the experts sits in host RAM, and writing is slower for
  it. A host with about 31 GB available holds everything; one below about
  19.8 GB is refused at start, naming the bytes short.
- The NVFP4 file loads on a Blackwell card of 32 GB or more. Every other card
  runs the trellis file.
- Every figure is from one card of its kind, and each finding states its own
  conditions.

## Read more

- [Models and artifacts](../concepts/models-and-artifacts.md#qwen4-35b-a3b): its two files and where each part lives.
- [Speculative decoding](../concepts/speculative-decoding.md#mtp-for-qwen4-35b-a3b): the MTP head and the DFlash2 drafter.
- [A 125B MoE on a 32 GB card](flash-next.md): the same architecture where the experts do not fit.
- [How close each model is to its BF16](kld-against-bf16.md#qwen4-35b-a3b): the KLD of both files.
