<p align="center">
  <img src="web/assets/images/logo-trasparent.png" alt="Ignis" width="140">
</p>

<h1 align="center">Ignis</h1>

<p align="center">
  <b>A single-GPU inference engine for Qwen4 (the 35B-A3B MoE), Qwen3.8 (the 27B and the 125B Flash-Next MoE) and Qwen-Image-2.1, built for the load an agent makes.</b>
</p>

<p align="center">
  OpenAI-compatible HTTP API &nbsp;·&nbsp; Rust core &nbsp;·&nbsp; C++/CUDA kernel leaf &nbsp;·&nbsp; one RTX card
</p>

<p align="center">
  <img alt="license Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-d94b1f?style=flat-square">
  <img alt="cards NVIDIA RTX from the RTX 30 series on, of 12 GB or more" src="https://img.shields.io/badge/cards-RTX%2030%20series%20on%20%7C%2012%20GB%20or%20more-d94b1f?style=flat-square">
  <img alt="models Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen-Image-2.1-Turbo" src="https://img.shields.io/badge/models-Qwen4--35B--A3B%20%7C%20Qwen3.8--27B%20%7C%20Flash--Next%20125B%20MoE%20%7C%20Qwen--Image--2.1-d94b1f?style=flat-square">
  <img alt="API OpenAI-compatible" src="https://img.shields.io/badge/API-OpenAI--compatible-d94b1f?style=flat-square">
  <br>
  <a href="https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis"><img alt="Qwen4-35B-A3B NVFP4 weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen4--35B--A3B%20NVFP4-ffb000?style=flat-square"></a>
  <a href="https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis"><img alt="Qwen4-35B-A3B weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen4--35B--A3B%20trellis%203%20bpw-ffb000?style=flat-square"></a>
  <a href="https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer"><img alt="weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen3.8--27B%20NVFP4%20%2B%20DFlash2-ffb000?style=flat-square"></a>
  <a href="https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer"><img alt="uncensored weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-uncensored%20(abliterated)-ffb000?style=flat-square"></a>
  <a href="https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-ignis"><img alt="16 GB card weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen3.8--27B%2016%20GB%20trellis%203%20bpw-ffb000?style=flat-square"></a>
  <a href="https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis"><img alt="Flash-Next weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen3.8--Flash--Next%20trellis%202.5%20bpw-ffb000?style=flat-square"></a>
  <a href="https://huggingface.co/gpillon/ignis-image-2.1-turbo"><img alt="image model weights on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20weights-Qwen--Image--2.1--Turbo%20(non--commercial)-ffb000?style=flat-square"></a>
</p>

<table align="center">
  <tr>
    <td align="center"><b>~430-1,025 tok/s</b><br><sub>one request, free prose up to structured text</sub></td>
    <td align="center"><b>832 tok/s</b><br><sub>recorded agent requests, one at a time</sub></td>
    <td align="center"><b>~30,700 tok/s</b><br><sub>cold prefill, 65K prompt</sub></td>
    <td align="center"><b>~0.12 s</b><br><sub>first token of an agent request, its prompt reused</sub></td>
    <td align="center"><b>1M</b><br><sub>context, as trained, with vision and MTP</sub></td>
    <td align="center"><b>12 GB</b><br><sub>the smallest card it runs on</sub></td>
    <td align="center"><b>311 tok/s</b><br><sub>writing code on a 16 GB RTX 5080</sub></td>
    <td align="center"><b>0.054</b><br><sub>KLD from BF16, written tokens, NVFP4</sub></td>
  </tr>
</table>

<p align="center"><sub><b>Qwen4-35B-A3B</b>, measured on one RTX 5090, 64 GB DDR4-3200 MT/s, PCIe 3.0, unless a tile names another card. How, and against what: <a href="#how-fast">How fast</a>.</sub></p>

<p align="center"><sub>On the same RTX 5090: <b>Qwen3.8-27B</b> up to ~800 tok/s on one lane and 2,160 across eight, a decision in ~36 ms with zero tokens decoded &nbsp;·&nbsp; <b>Flash-Next</b>, a 125B MoE, ~100 tok/s &nbsp;·&nbsp; a 2048² image in ~7.9 s.</sub></p>

<p align="center">
  <a href="https://gpillon.github.io/ignis/"><b>📖 The documentation: gpillon.github.io/ignis</b></a><br>
  <a href="https://gpillon.github.io/ignis/start/quick-start/">Quick start</a> &nbsp;·&nbsp;
  <a href="https://gpillon.github.io/ignis/why-ignis/">Why ignis</a> &nbsp;·&nbsp;
  <a href="https://gpillon.github.io/ignis/playground/">The Playground, view by view</a> &nbsp;·&nbsp;
  <a href="https://gpillon.github.io/ignis/reference/configuration/">Every config field</a> &nbsp;·&nbsp;
  <a href="https://gpillon.github.io/ignis/changelog/">Changelog</a>
</p>

> [!TIP]
> **Qwen4-35B-A3B runs on any RTX card from the RTX 30 series on, from 12 GB up.**
> `ignis-server --model-id qwen4-35b-a3b` picks the file made for your card,
> downloads it and serves it with that card's profile: one `.ignis` file with
> its drafters and its vision tower inside
> ([which file, on which card](docs/user/concepts/models-and-artifacts.md#which-file-qwen4-35b-a3b-loads)).

> **AI agents** working for a user (asked what ignis is, whether it runs on this machine, to install it or to connect a client): the checks, the steps and the choices that are the user's are on [the agent path](docs/user/paths/agent.md) ([raw Markdown](https://raw.githubusercontent.com/gpillon/ignis/main/docs/user/paths/agent.md); every page of the guide as Markdown: [llms.txt](https://gpillon.github.io/ignis/llms.txt)).
> Working on ignis itself: [AGENTS.md](AGENTS.md). Working in a fork: [what to send upstream, and how](docs/user/contributing/forks.md) ([raw Markdown](https://raw.githubusercontent.com/gpillon/ignis/main/docs/user/contributing/forks.md)).

https://github.com/user-attachments/assets/ed4eab53-6a9e-4f5b-b37c-226fcc0784a7

<p align="center"><sub>▶ <b>Ignis in 90 seconds</b>: a single-GPU inference engine built for coding agents. Also <a href="https://www.youtube.com/watch?v=XLjfh5rNy6A">on YouTube</a>.</sub></p>

---

Ignis is a deliberately specialized engine: **Qwen models, on NVIDIA RTX
cards**. It gives up generality and takes back speed. It serves streaming and
non-streaming completions over the OpenAI v1 API, and is shaped around the
workload a developer actually produces: *one main agent plus a handful of
subagents hitting the same card at once*. Up to eight resident decode lanes run
as one batch-wide round; the paged KV cache is budgeted in bytes rather than in
sequences; conversation state survives the request that built it; a loop in
the model's reasoning is caught while it streams and taken back; images are
evidence, not an afterthought; and a decision can be answered without
generating a single token. A Playground, a live Monitor and Prometheus
metrics ship in the binary.

**Qwen4-35B-A3B is the fast one.** A 35B mixture of experts with 3B active,
trained for a 1,048,576-token context, that reads images and calls tools. On an
RTX 5090 every expert sits in VRAM and the model's own MTP head drafts up to
seven tokens a round: one request writes structured text at **1,025 tok/s**,
recorded agent requests at **832**, conversation at 563 and prose at 433. A
cold 65,536-token prompt gives its first token in **2.13 s**, and an agent
request whose prompt is still held in about 0.12 s. It comes in two files, and the server
picks yours: NVFP4 experts for a Blackwell card of 32 GB or more, and a trellis
code at 3 bits per weight for every other card from 12 GB up, where the
experts that do not fit in VRAM stream from host RAM
([speed, card by card](#qwen4-35b-a3b-card-by-card)).

**Qwen3.8-27B is the dense one**, and the one with every feature today:
structured output, strict tools and every `/v1/decide` question run on it.
From 0.12.2 Qwen4-35B-A3B serves structured output and strict tools too, a
JSON answer held to its schema at 0.978 of the speed of the same question
answered free with its MTP head and a held tool call at 1.00 of a free one
beside other requests, and answers `/v1/decide`, a `locate` over logs and
records included, by file, its attention heads reading a `point` on an image
of at least 2,048 or 2,560 px, by file. The 27B's NVFP4 loads on a single Blackwell card, an
**RTX 5090** or an **RTX PRO 6000**, and on the 5090 writes a JSON answer at
794 tok/s on one lane and eight of them at once at 2,144.

**Qwen3.8-Flash-Next is the big one**: a 125B MoE with 6B active, on the
same 32 GB card. Its 48 × 512 experts are re-quantized to a trellis code at 2.5
bits per weight on average (2 to 4 bits per expert, from calibration error); a
VRAM cache holds the hot ones and the rest stream from pinned host RAM, about
**100 tok/s at one lane on a PCIe 3.0 board**
([weights and numbers](https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis)).
From 0.12.2 it serves structured output too, its MTP head kept: a JSON answer
held to its schema at 1.10 of the speed of the same question answered free on
the 5090
([measured](docs/findings/2026-12-23-flash-next-holds-an-answer-to-its-schema-with-its-mtp-head.md)).
On a 96 GB RTX PRO 6000 every expert stays in VRAM with no copy in host RAM,
and the built-in `rtxpro6000` profile drafts with the model's own MTP head:
about 258 tok/s at one lane on code and 427 tok/s across eight
([measured](docs/findings/2026-10-18-rtxpro6000-profile-measured.md)).
And it makes pictures: **Qwen-Image-2.1-Turbo**, on FP8 GEMM and 8-bit
attention kernels for the 5090, serves OpenAI's image generation and edit routes — a
2048x2048 image in about 7.9 s end to end, an edit from up to ten input images,
the prompt optionally rewritten first by the 27B
([Images made](#images-made-on-the-same-card)). Its weights are for
non-commercial use only.

**What it runs on.** The RTX 5090 and the RTX PRO 6000 run every model, and
the 16 GB RTX 50 cards the 27B's 16 GB entries and Qwen4-35B-A3B. The **RTX
3090 and 3090 Ti** are supported, on the same two; the **RTX 4090** and the
16 GB RTX 40 cards are verified for correctness: the release's sm_86 gate passed
on an Ada Lovelace card (sm_89)
([the finding](docs/findings/2026-11-08-sm86-gate-on-the-release-range.md)). A
**12 GB card** (the RTX 5070, the 12 GB RTX 4070 family, the RTX 3060
12 GB, the RTX 3080 Ti) runs Qwen4-35B-A3B on four lanes, or the 27B from its
12 GB entry on one. The releases
are built for compute capabilities 8.6 and 12.0, so RTX 30 and RTX 40 cards run
them. The NVFP4 files, Flash-Next and the image model load on Blackwell
alone, on a card of 32 GB or more; Qwen4-35B-A3B's trellis file loads on a card
of 12 GB or more of every generation the release builds for. Below 24 GB part
of its experts sits in host RAM: a host with about 31 GB available holds
everything, and one below about 19.8 GB is refused at start
([every model on every card](docs/user/reference/models.md#where-each-model-loads)).
[The DGX Spark](docs/user/guides/dgx-spark.md) has an experimental build. The
figures here are measured on an RTX 5090 unless they name another card
([the guide's list](https://gpillon.github.io/ignis/start/#what-it-runs-on)).

The 27B also fits a **16 GB card** (RTX 5060 Ti 16 GB, 5070 Ti, 5080), from a
second artifact: its body re-encoded in a trellis code at about 3 bits per
weight, 12.5 GiB on disk, with the same DFlash2 drafter. On such a card the
server picks the `rtx-16gb` profile and that artifact by itself, 262,144
tokens of context on two lanes, and the artifact passed four pre-registered
quality gates against the NVFP4 it stands in for: its KL divergence from BF16
is 0.77-0.82x the NVFP4's. It has not run on a 16 GB card yet. On the 5090 held
to 16 GiB it decodes **416 tok/s at one lane** on coding prompts at 8K of
context; on a 5080 the estimate is 243-307
([the 27B on a 16 GB card](#the-27b-on-a-16-gb-card)).

The server switches between these models without a restart — a request that
names another model is held and answered by it — and unloads an idle one after
five minutes so the card is free for other work; the next request loads it
again.

Rust owns everything above the *step* — scheduling, admission, KV accounting,
serving. The forward pass and all GPU compute live in a C++/CUDA static
library behind a flat, device-resident step-level C ABI. The engine is its own
dogfood target, and partly there already: it serves some of the coding agents
that build it, and the rest of that is what the remaining work is for.

## TL;DR

Take a build from **[Releases](https://github.com/gpillon/ignis/releases)** — a
Windows `.zip`, a Linux `.tar.gz`, or the `linux/amd64` container image on
`ghcr.io/gpillon/ignis`. Run it on an RTX 50, RTX PRO 6000 or RTX 30 card; the
releases are built for compute capabilities 8.6 and 12.0.
(Every push to `main` that
changes code also publishes a rolling development build, **not a release**: the image
`ghcr.io/gpillon/ignis:develop` and the `develop` prerelease.)

```
ignis-server --model-id qwen4-35b-a3b
```

That is Qwen4-35B-A3B, fetched first if it is not on disk (34 GB on a 32 GB
Blackwell card, 28 GB on any other), with MTP drafting, image input and the
context your card's profile gives it. For the 27B:

```
ignis-server --model-max-context 524288 \
  --spec-backend dflash2 --vision-enabled
```

No model yet? It offers to fetch one. Those flags set the 512K context `make`
serves (YaRN x2, which the default `auto` rope scaling picks for it), DFlash2
speculative decoding and image input; the Prometheus
metrics the Playground's Monitor reads are on by default. A bare `ignis-server`
already gets DFlash2 and image input from the built-in `rtx5090` profile, with
a 1M context (YaRN x4). On a 16 GB card, run a bare `ignis-server`
instead: it takes the `rtx-16gb` profile and offers to fetch the 27B's
16 GB artifact, while the flags above ask for a longer context than that card's KV
pool holds. Flash-Next is `--model-id
qwen3.8-flash-next`; the flags `make` serves it with are on its
[weights card](https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis).
The image model is `ignis-image-2.1-turbo`: once `ignis-server model download
ignis-image-2.1-turbo` has fetched it, a request to `/v1/images/generations`
naming it switches the running server to it.

Then the OpenAI API is on <http://127.0.0.1:8000/v1>, the Playground and its
Monitor on <http://127.0.0.1:8000/ui/>, and Prometheus on
<http://127.0.0.1:9464/metrics>. The weights are on Hugging Face:
Qwen4-35B-A3B's two files, the 27B in three flavours, the standard one, an
uncensored one and the 16 GB card's, and Flash-Next:
[The weights](#the-weights). Everything
else — the container, building from a checkout, every flag — is
[Quick start](#quick-start) and the [user guide](https://gpillon.github.io/ignis/).

## How fast

### Qwen4-35B-A3B

**On one RTX 5090**: the NVFP4 file, hq-e8-2b KV, the MTP head. Structured text
is greedy, conversation and prose sampled at temperature 0.6; every prompt is
real text.

| load | result | source |
|---|---:|---|
| one request, structured text / conversation / free prose | **1,025** / **563** / **433 tok/s** | [the round's launches overlapped](docs/findings/2026-12-16-qwen4-35b-a3bs-nvfp4-experts-start-under-the-router-programmatic-dependents-from-the-mix-on.md) |
| recorded agent requests, one at a time, temperature 0 / 1 | **832** / **763 tok/s** | same |
| code, 2 / 4 / 8 requests at once, all together | **1,173** / **1,502** / **1,981 tok/s** | [32 rows a round](docs/findings/2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md) |
| first token of a cold prompt, 8,192 / 65,536 tokens | **0.29** / **2.13 s** (28,600 / 30,700 tok/s) | [the prompt read in 0.12.0](docs/findings/2026-12-12-qwen4-35b-a3b-prompt-read-before-and-after-954.md) |
| first token of a cold 254,000-token prompt, under the profiler | **9.2 s** | same |
| first token of an agent request, cold / its prompt reused | **0.91** / **0.12 s** | same |
| KL divergence from BF16, written tokens / a prompt's | **0.054** / **0.075** | [the prompt's products at 8 bits](docs/findings/2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md) |

#### Qwen4-35B-A3B, card by card

The trellis file, on cards of each class:

| card | writing code, one request | four at once | eight at once | first token, 65,536-token prompt |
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
  at a context of 131,072 tokens ([several requests at once](docs/findings/2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md),
  [one request on the RTX 3090](docs/findings/2026-12-18-on-an-rtx-3090-a-qwen4-35b-a3b-verify-round-within-8-rows-is-faster-in-one-launch.md)).
  The RTX 3090's first token is with every piece of the prompt on INT8, its
  default; a 16K prompt's comes in **2.60 s**
  ([the RTX 3090's prompt](docs/findings/2026-12-15-qwen4-35b-a3b-on-an-rtx-3090-with-every-int8-prompt-piece-rotated-and-the-dense-copies-made-by-each-call-the-first-token-47-percent-sooner-the-writing-held.md)).
- **RTX 5070 Ti and RTX 3060**: drafting up to seven tokens, their profiles'
  default ([the new head](docs/findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
- **RTX 5080, RTX 5070 and RTX 5060 Ti**: from before that, at two drafts, and
  before 0.12.0's faster prompt read
  ([the cards' finding](docs/findings/2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md)).

### Qwen3.8-27B

**On one RTX 5090** — Qwen3.8-27B NVFP4, hq-e8-2b KV, DFlash2 speculative
decoding with 15 draft tokens (the `rtx5090` profile's), FP8 exception weights;
JSON answers greedy, conversations and prose sampled at temperature 0.6. The
served context is **512K tokens**: the checkpoint's native 262,144 stretched by
YaRN x2, as the TL;DR flags and `make` set it. These runs used a 262,144-token
maximum; the 2026-11-30 figures are means over four runs:

| load | throughput | source |
|---|---:|---|
| one lane, a JSON answer / a conversation / free prose | **794** / **222** / **185 tok/s** | [the extended round in one pass](docs/findings/2026-11-30-the-27bs-extended-round-in-one-pass-served-on-the-rtx-5090.md) |
| the same JSON answer, 2 / 4 / 8 at once, aggregate | **1,244** / **1,811** / **2,144 tok/s** | same |
| one lane, a less predictable set, all greedy: a JSON array / a conversation / a story | **446** / **194** / **173 tok/s** | same |
| one lane, the answer to a 253,440-token prompt | **288 tok/s** | same |
| one lane, eight coding prompts (write, edit, explain), geometric mean, 7 draft tokens, September 2026 | **367 tok/s** | [upstream quick wins](docs/findings/2026-09-24-upstream-quick-wins-ab.md) |

**Other engines, same card, the 27B too** — single-stream decode as their
authors published it:

| engine | weights and speculation | single-stream decode | source |
|---|---|---:|---|
| SGLang v0.5.20 | NVFP4, MTP with 4 tokens | 152 tok/s (93 without speculation) | [lucacadalora/sglang-rtx5090-mtp, 2026-09-23](https://github.com/lucacadalora/sglang-rtx5090-mtp) |
| llama.cpp | NVFP4-MTP GGUF, q8_0 KV, MTP with 4 tokens | 122–142 tok/s | [DataCamp, 2026-08-25](https://www.datacamp.com/tutorial/how-to-run-qwen3-8-27b-locally) |
| llama.cpp | MTP | 70.5 tok/s | [HF discussion #132](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/132) |

Those rows are other people's runs: their prompts, their drafters, their
context lengths. They are not a same-session benchmark, so read them as an order
of magnitude, not a ratio. **Prefill was where ignis trailed; 0.7.3 made it
30-53% faster on long prompts.**
- **ignis**, measured cold: **11,344 tok/s on a 46K prompt, 9,008 on a 105K one**
  ([the GDN prefill on Blackwell](docs/findings/2026-11-08-blackwell-gdn-prefill-on-ignis-kernels.md)).
  Since 0.7.3 the prefill attention reads the compressed KV directly, instead of
  expanding it into BF16 planes first: +30% at 46K and +53% at 105K against
  0.7.2's kernels in one A/B session
  ([no prompt planes](docs/findings/2026-10-21-prefill-attention-without-prompt-planes.md)).
  A 2,048-token prefill chunk adds 2% more
  ([the 2,048 chunk](docs/findings/2026-10-21-the-27b-prefill-chunk-at-2048.md)).
  Decode is unchanged, and the KL divergence from BF16 is lower. ignis's own
  gated delta net prefill kernels, Blackwell's route since they measured
  faster there, add 4.8% at 46K and 3.9% at 105K against the vendored ones in
  one session; the rest of the move from the 9,717 and 7,865 measured with
  0.7.3 came from changes since, not measured apart.
- **One same-session bench, someone else's**
  ([mkyt/qwen3-27b-5090](https://github.com/mkyt/qwen3-27b-5090), a 5090 at a
  400 W limit, 2026-10-11), cold 73K prompt:
  - NInfer 7,000;
  - that engine 8,800 (its attention runs on FP4/FP8 tensor cores).

**The one same-session comparison** is against
[NInfer](#lineage), the engine whose kernels ignis started from: same artifact,
same card, one session, two process launches per side, before ignis had
speculative decoding. ignis is **1.06x the reference at one lane and 3.07x at
four**, and 3% behind it on inter-token latency p95
([hq vs BF16 live/live](docs/findings/2026-09-13-hq-vs-bf16-live-live.md)).

## What sets it apart

Every number below is a measurement on a 5090, the 27B's unless a line names
another model. Each topic is told in full,
with how it works, how to see it and where its numbers come from, in the
guide's [Why ignis](https://gpillon.github.io/ignis/why-ignis/) section.

### The decode round

- **One batch-wide round for all eight lanes**, replayed from **per-width CUDA
  graphs** (widths 1..8), not one launch sequence per sequence.
- At one lane with DFlash2, the round is **1,166 graph nodes and 15.81 ms of
  device time that is weight streaming at the card's bandwidth** — the backbone
  GEMM at 100% of roofline (a fit good to about ±10%), the output head at 86%.
  Graph submission costs 2.2% of it, and the whole remaining headroom is the
  4.8% the device spends idle. At eight lanes the round is 32.18 ms.
- Prefill and decode **take turns a chunk at a time**, so a long prompt holds
  the lanes already generating for one chunk, not for the whole prompt;
  `model.decode_share` sets the share of the card they keep meanwhile.

### Speculative decoding (DFlash2)

- The served artifact carries a **grafted DFlash2 drafter**; `--spec-backend dflash2
  --spec-draft-tokens <n>` runs draft-and-verify rounds against it, `<n>` the window the
  profile sets (15 on the RTX 5090, 7 elsewhere) when the flag is left out.
- The drafter's vendored top-k gave one warp to each of seven columns over a
  248k vocabulary and spent 3,145 µs — 16.4% of decode kernel time — to move
  2.0 µs of memory. **Our row-split replacement does it in 44 µs at a
  bit-identical answer: 17.6% of a decode round, +21% decode throughput at one
  lane**. A vendored kernel *measured* as the bottleneck may be replaced — an
  exemption to verbatim vendoring.

### KV that costs bytes, not sequences

- **hq-e8-2b** is the serving KV format: a sequence-token costs **9,216 bytes
  against BF16's 65,536 — 7.11x the capacity**, so eight lanes at a 40,960
  context need ~3.02 GB instead of 20 GiB. The capacity has a measured price:
  against BF16 KV, hq-e8-2b adds 0.018 KLD at 32K and 0.022 at 64K, half as
  much again as the weights' own, and about a point of top-1
  ([KLD against BF16](docs/findings/2026-09-24-kld-against-bf16.md)).
- BF16 is retained, not deprecated: it is the format every correctness oracle
  runs against.
- The GQA workspace zeroing is **dead work under hq** — every byte the next
  launch reads it writes itself — and removing it is worth 2.12% of GQA layer
  device time on a 70K prefill.

### State that outlives its request

- **Cross-request reuse**: a prompt checkpoint captured at the generation
  opener, a retained prefix shared between siblings, and a lazy spill into a
  pinned **KV-RAM** host tier with unified eviction.
- A device-to-device prefix clone is **0.25 ms for 148 MiB — 96x cheaper than a
  PCIe round trip and ~8,000x cheaper than re-prefilling the head**; a
  full-context snapshot/restore round trip is ~90 ms, about 100x cheaper than
  the re-prefill it replaces.
- The retained checkpoints and prefixes live in **pinned host memory**, not in
  VRAM, so the KV pool gets that room: **475K -> ~680K tokens at level
  throughput**, measured on the 262,144-token default load of 2026-09-29 (the
  5090 profile's pool now holds its 1,048,576-token context where the card has
  the free memory it needs at start: [Profiles](docs/user/concepts/profiles.md#rtx5090))
  ([retained slots on the host](docs/findings/2026-09-28-retained-slots-on-the-host.md)).
- Below KV-RAM, a **KV-disk** tier takes the state of an evicted sequence and
  gives it back where it stopped: a ~1 GB spill takes ~0.63 s beside two
  decoding Flash-Next lanes, costing their inter-token p50 3-8%
  ([KV-disk contention](docs/findings/2026-10-08-kv-disk-contention-on-the-volume.md);
  on by default for Flash-Next).
- What a request resumed is reported, not guessed: `cached_tokens` on the
  usage, and the done line names the tier and the kind of reuse it came from.

### A VRAM plan, decided at load

- Every byte the process will hold is **reserved and laid out before the first
  request**, and the plan is printed: weights, workspaces, lane state, decode
  and drafter graphs, retained slots, media embeddings, and whatever is left
  becomes the KV pool. The Monitor shows that plan beside what is in use —
  [see it](#the-playground).
- The load that used to grow the process **2,734 MiB in 14 minutes now grows it
  6 MiB in 24.5**, and the printed plan matches what the OS reports to within
  16 MiB. No paging, no surprise at minute forty.
- In 0.7.3 the 27B handed **up to 2.4 GB of VRAM back to the KV pool**. The
  prefill attention no longer holds prompt planes (up to 1.02 GB, ~0.6 GB with
  image input on), and the 1.35 GB token embedding lives in pinned host
  memory, at ~1 µs per prompt token. On the 5090 the built-in profile's context went from 786,432 to
  **917,504 tokens, with image input and DFlash2 still on**
  ([embedding in host memory](docs/findings/2026-10-21-token-embedding-in-host-memory.md)).

### Lanes that know who is asking

- A request states its own **lane tag** — `interactive` or `agent` — through the
  `class` extension field or an `@<lane>` suffix on the model name. The tag
  drives protection, backfill priority and eviction order, so a burst of
  subagents fills the lanes a foreground conversation is not using instead of
  evicting it.
- Admission is a full state machine: protection, backfill class, temporal
  credit, frontier distance.

### The Responses API, over a WebSocket

- `/v1/responses` is OpenAI's Responses API — the wire Codex CLI, the OpenAI
  SDKs and the Agents SDK speak: streaming events, function tools,
  `tool_choice` (`required` and a named function force the call), reasoning
  items passed back and forth.
- **WebSocket mode** on `GET /v1/responses`: one connection per agent,
  `previous_response_id` plus only the new items on each turn instead of the
  whole history, a `generate: false` prewarm that really prefills and keeps
  the prompt state, and several streams multiplexed on one socket.
- **A full engine queues the request** on the socket, in one first-in
  first-out order across every connection, where HTTP would answer `503` and
  leave the retry to the client. Closing the socket cancels what it had
  running.
- The Playground talks to the server over that socket, so parallel agents
  are not held to the browser's six connections per host.

### Reasoning that finishes

- **A loop in the reasoning is taken back while it streams.** About a third of
  first turns on a long enumeration loop, at the model card's sampling — on
  NInfer with the same weights too, so the loop is the model's
  ([reasoning loops](docs/findings/2026-10-12-reasoning-loops-are-the-models.md)).
  The guard scores the reasoning as it is written; once a loop persists, it
  cuts back to the last clean window, puts a nudge in the model's own words,
  and the generation goes on in the same response. The client sees a tag where
  the loop was and `rewound_tokens` in the usage; the reasoning sent back on
  the next turn is repaired to what the model saw.
- Scored on recorded runs of the prompt its thresholds were tuned on, it
  catches **25 of 25 harmful loops**, and **6 of 7 on 40 fresh seeds**. It
  also catches a block written twice back to back, however long:
  on the recorded opencode and qwen-code sessions it was tuned against it
  fires only on the 21 parts that loop verbatim. On 79K- and 138K-token agent
  contexts a rewind restores the prompt in 0.08-0.10 s
  ([a loop persists](docs/findings/2026-10-16-a-loop-persists.md),
  [a loop longer than the window](docs/findings/2026-11-27-a-loop-longer-than-the-window-repeats-verbatim.md),
  [the guard](docs/findings/2026-10-14-reasoning-loop-guard.md)).
- **An end of turn drawn inside the reasoning closes it** — it becomes
  `</think>`, and the model goes on to the answer or the tool call it was
  writing instead of returning reasoning and nothing else.
- **A thinking budget whose close answers**: past the budget the reasoning is
  closed with a sentence that tells the model to answer from what it has,
  without one more tool call — the deferral that kept two agent sessions
  looping for 15 and 32 turns ([a close that answers](docs/findings/2026-10-01-a-close-that-answers.md)).

### System One decisions, answered without generating (`/v1/systemone`, `/v1/decide`)

- **The System One API, on a local model**: the typed-decision API the Jev
  model is served under, with the same route (`POST /v1/systemone`), body and
  error statuses, also served as `POST /v1/decide`.
- A **classification is not a completion**. The endpoint prefills the
  evidence once and reads the answer out of the logits at a single position.
- Seven primitives: **`noul`** (yes/no), **`choice`** and **`score`**; one
  constrained digit per step, **`number`**, **`point`** and **`box`**; and
  **`locate`**, which finds a line in a log or a passage in a text from the
  attention heads and a labelled choice, generating nothing.
- On 144 authored decisions the declared options hold a median **99.8%** of the
  model's distribution, and the readout costs **~36.5 ms and zero decoded
  tokens** at 0.934 balanced accuracy on the layout first measured; moving the
  evidence into the system block takes it to **0.963**, a difference of 4 of
  the 144 rows.
- `point` lands inside the target on four pre-registered sets of screenshots
  through the served endpoint: **236 of 240, 240 of 240, 120 of 120 and 60 of
  60** ([the sub-cell reading](docs/findings/2026-09-23-the-sub-cell-reading-holds-through-decide.md)).
- `locate` finds the line on fresh cluster logs of **100K to 1M tokens 21 times
  out of 23, median 2.6 s**, with no long prefill and no token decoded
  ([zero-decode locate](docs/findings/2026-09-28-zero-decode-locate-very-long-logs-and-prose.md)).
- A System One client reaches this engine by changing its base URL; `model`
  is left out or names the model ignis serves. From 0.12.2 an answer also
  carries the share of "the evidence does not settle this", so its
  probabilities sum to less than 1; `"undetermined": "off"` answers as before,
  byte for byte ([when the evidence does not settle the question](docs/user/api/decide.md#when-the-evidence-does-not-settle-the-question)).

### Images as evidence

- `--vision-enabled` loads the tower and reserves its workspace; images arrive inline
  as data URIs or as URLs the server fetches, prepares and caches.
- The encoder output is kept past its request, keyed by content digest and
  grid: **four questions over one 4096x4096 screenshot go from 27.92 s to
  13.24 s** on one encode instead of four, and 9.49 s when the picture was
  already seen.
- The tower's quadratic curve is the checkpoint's own scheme, not a bug: 88.2%
  of a 16,384-column encode is the attention kernel, holding 164.7 TFLOP/s with
  0.1% device idle, so 3.67 s is the worst case per image — and the only lever
  is sending a smaller one.

### Images made, on the same card

- **Qwen-Image-2.1-Turbo** (`ignis-image-2.1-turbo`) is served on OpenAI's
  routes, `POST /v1/images/generations` and `POST /v1/images/edits`: the
  checkpoint's seven presets (2048x2048 to 2752x1536) and 1024x1024, 1 to 10
  input images per edit, transparent backgrounds, progress streamed as
  server-sent events.
- The 8-step denoising loop is **1.20 s at 1024x1024 and 6.11 s at
  2048x2048**, its FP8 GEMM at 67-73% of the published bar for the card and
  its 8-bit attention at 88-93% ([the image leaf](docs/findings/2026-10-14-image-model-on-the-5090.md)).
  Served end to end, a 2048x2048 generation is **7.87 s** and a two-image
  edit 9.48 s ([spec 05, live run, issue #322](https://github.com/gpillon/ignis/issues/322)).
- `prompt_enhancement` has the 27B rewrite the prompt with Qwen's own system
  prompts before the image model reads it; with the 27B loaded, the rewrite
  runs first and the server switches once.
- In the Playground, the Image view keeps **image sessions** — every step,
  marks drawn on a picture or sent as a mask, "change only the marked area" —
  and the chat has a `make_image` tool: the page switches to the image model,
  makes the pictures, and switches back.
- **The weights are under the Qwen Research License, non-commercial use
  only**: do not serve the image model in a commercial product.

### Speech to text, on the CPU, beside the card

- **Qwen3-ASR** is served on OpenAI's route, `POST /v1/audio/transcriptions`,
  on the CPU: it never takes VRAM from the model on the card, and runs while
  that model switches or is unloaded. It is loaded by the first request and
  unloaded after `speech.idle_unload` seconds without one. It is **off until
  its files are on disk** (`ignis-server model download qwen3-asr-1.7b`);
  nothing downloads by itself, and `GET /v1/models` carries a `speech` object
  saying whether it can serve and, if not, why.
- **OpenAI's clients work unchanged.** `model` may be absent, the speech
  model's id, or one of `speech.compat_names` (`whisper-1`,
  `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, ...): Aider works with
  `OPENAI_API_BASE` pointed here and its hard-coded `whisper-1`. The answers
  are `json`, `text` and `verbose_json`, or Server-Sent Events with `stream`;
  `prompt` and `keywords[]` give the model context, `language` forces the
  language. A field the server does not do (`srt`, word timestamps,
  diarization, `temperature` other than 0) is a `400` naming it.
- **Live dictation** goes over OpenAI's Realtime transcription session,
  `GET /v1/realtime?intent=transcription`: PCM16 appends at 24 kHz (16 kHz, the
  model's own rate, as an extension), `server_vad` by default (Silero VAD,
  ported to Rust, finds each utterance and commits it after its silence, at
  OpenAI's 0.5 / 300 ms / 500 ms) or a manual commit with
  `turn_detection: null`, and the text as it settles. `delta` events carry
  stable text only, so they join to the
  transcript `completed` carries; a session that opts in with
  `session.ignis.provisional_tail` also gets the tail the model may still
  revise. The audio is encoded while it arrives, so a commit leaves only the
  last seconds to decode. Up to four sessions (`speech.max_sessions`), served
  ahead of the queued clips. See
  [live transcription](docs/user/api/realtime-transcription.md).
- **Requirements.** A CPU with AVX2 (Haswell, 2013, or later) on x86-64 —
  an aarch64 host too, on NEON kernels of its own — and 1.4 to 3.1 GB of
  RAM while the model is in use. WAV, FLAC, MP3 and AAC are decoded,
  and the Ogg and Matroska/WebM containers when they carry FLAC; Opus is not
  decoded yet. A clip may be 20 minutes long, and is never split: the wait is
  proportional to the audio, a few times faster than real time on a desktop CPU
  and slower on a 4-core one; one clip runs at a time, and up to four wait
  (`speech.max_queue`), then `503` with `Retry-After`.
- **Forcing `language` Italianises English jargon**: the model hears a
  sentence in Italian with English terms best left to detect the language on its
  own; force it only when it guesses wrong.
- **Dictation in the Playground.** A mic beside Send, in the Image studio and
  on Decide's prose fields, or Ctrl+Shift+Space (held, push-to-talk): the
  words show as they settle, and the text lands at the cursor, never sent by
  itself ([dictating a prompt](docs/user/playground/chat.md#dictating-a-prompt)).

### Models that come and go

- **One card, one model at a time, no restart.** `POST /v1/models/switch`
  moves the server between Qwen4-35B-A3B, the 27B, Flash-Next and the image model; a request
  whose `model` names another known model triggers the same switch and is
  held until that model serves — no retry loop in the client. On the 5090 the
  27B to the image model is 10.0 s, and back 11.3 s.
- **Idle unload**: after five minutes with no request the model is unloaded
  — VRAM, pinned host memory and KV-RAM all freed for other programs — and the
  server stays up; the next request loads it again and is answered.
  Polling `/v1/models` or `/metrics` neither keeps it loaded nor loads it.
- **`GET /v1/models` lists what a request can be served by.** The loaded
  model comes first, then every model whose weights are on disk, so a client's
  model picker shows them all. A model whose weights are gone is a 404 and
  never tears the loaded one down.
- **A catalog it fetches from**: `ignis-server model download <id>`, every
  file pinned at a revision and its size and SHA-256 checked before use; an
  operator catalog file and a mirror endpoint for private or air-gapped
  machines.

### The 27B on a 16 GB card

- **A second body for the same model.** The 16 GB entry, `qwen3.8-27b-16g`,
  is the 27B with its linear layers in a trellis code at about 3 bits per
  weight (a repack of a public 3.0 bpw EXL3 quantization), read by dense
  kernels of ignis's own, beside the NVFP4 artifact's token embedding and
  DFlash2 drafter: **12.5 GiB on disk** against 18.1 GiB.
- **Chosen by the card.** Under `--profile auto` a card from 14 GiB up to
  20 GiB (a card under 14 GiB has a class
  of its own) takes
  `rtx-16gb` (262,144 tokens of context, two lanes, DFlash2 with 7 drafts,
  no image input), and the default id `qwen3.8-27b` resolves to the 16 GB
  entry. On a 5090 held to a 16 GiB budget the load fits with nothing
  adapted, and at 15 GiB too; at 13 GiB it lowers its context to 65,536
  instead of refusing, and `GET /v1/models` says what it adapted. On a real
  card the budget is its free memory less the profile's 1,200 MiB headroom.
- **Four quality gates, registered before the run, all passed**, against the
  NVFP4 the 27B serves on 32 GB or against BF16: KL divergence from BF16
  **0.77x** the NVFP4's at the same prefill chunk (0.82x against the NVFP4 at
  its served chunk); MMLU-Pro 65.84% against BF16's 67.97% (exact McNemar p 0.31, not
  significantly lower); DFlash2 commits **0.996x** the NVFP4's tokens a round;
  reasoning loops on 9 of 32 turns against 14 of 32.
- **Speed, not yet measured on a 16 GB card.** On the 5090 held to 16 GiB, one
  lane decodes **416 tok/s** on coding prompts at 8K of context and 216 at
  253K, two lanes 684 together at 8K. Agent turns accept fewer drafts a round, which
  would scale these by about 0.58. Estimated from those for one lane at 8K: 5080 **243-307**, 5070 Ti
  **204-270**, 5060 Ti 16 GB **103-153 tok/s**. Prefill is the gap: 2.5x
  slower than the NVFP4's at 130K on the 5090.
- `ignis-bench small-card` writes one record of a 16 GB card's load and speed
  to paste into an issue: the guide's
  [the 27B on a 16 GB card](https://gpillon.github.io/ignis/why-ignis/sixteen-gb-cards/)
  has the sources.

### A context you can rescale

- **`auto` by default**: the 27B and Flash-Next are trained to **262,144
  positions** (Qwen4-35B-A3B to 1,048,576, so it needs no scaling), and
  rope scaling follows each model's context — no scaling up to 262,144, then
  YaRN at `max_context / 262,144` (4 for the 27B's **1,048,576** on the 5090,
  the most its attention serves; factor up to 64).
  `--model-rope-scaling yarn:F` or `none` overrides it. What a long-context
  probe must ask is a question about *relative* position — a literal needle
  at 320K is recalled with YaRN and without it. No probe so far separates the
  two tables, so `auto` is the principled default, not a measured gain in
  long-context recall.

### Batteries in the binary

- **The Playground** at `/ui/` — chat with tools and subagents, parallel
  sessions, image input, dictation, an Image studio, a Decide tab, a live Monitor and a
  Server view that downloads, loads and removes models and edits the running configuration. Built
  into the server, not a separate service.
- **One declaration per setting**: every option is a flag, an `IGNIS_*`
  variable and a key in a YAML or JSON config file, with per-model values and
  a built-in profile chosen by the card's memory by default (`--profile auto`:
  the measured `rtx5090`, `rtxpro6000` for the 96 GB card and the derived `rtx-16gb` for the 16 GB cards and `rtx-24gb` for the 24 GB cards); `GET`/`PATCH /v1/config`
  reads and changes the running server, reloading the model only for a field
  that needs it.
- **`POST /v1/tokenize`** counts a chat body's prompt exactly as it would be
  served — template, tools, thinking controls — without serving it.
- **Prometheus** on its own loopback listener, on by default (`--server-metrics false` turns it off), with the VRAM plan, retained
  state, KV pool occupancy, decision counters and request lifecycle.
- **It fetches its own model.** Started with no artifact, a GPU build asks, then
  downloads and verifies it.
- **`--server-api-key` and `--server-expose`** — a keyed public URL through a quick Cloudflare
  tunnel, key always required.
- **Linux and Windows**, a `linux/amd64` container image on `ghcr.io`, and
  release archives cut from the same build; an experimental arm64
  archive and image for the DGX Spark.

## The Playground

Every view and every control, with what it asks the server:
[the Playground, view by view](https://gpillon.github.io/ignis/playground/).

Agents running in parallel, each on its own lane, with the engine's own timings
beside every reply:

![The Playground running four subagents](docs/user/images/chat_agents_salute.png)

A decision over prose — the winner, the whole distribution, and a score read as
levels — answered out of one prefill with nothing generated:

![A text decision and its distribution](docs/user/images/decide_1.png)

The same endpoint over an image: a point, a box, and a yes/no, each a digit at a
time, with the model's self-reported uncertainty on every axis:

![A decision over an image, with point and box](docs/user/images/decide_2.png)

The Monitor scrapes the engine's own metrics: throughput, lane occupancy,
latency quantiles:

![The Monitor, live](docs/user/images/metrics_1.png)

...and what the load actually reserved, against the constants that bound it:

![The VRAM plan and retained state](docs/user/images/metrcs_2.png)

The Image view, a studio of image sessions: the prompt as the 27B rewrote it,
a transparent 2048x2048 picture, and the next step's edit already pointed at
it. Every step is kept in the browser, and a picture can be marked before it is
edited again:

![An image session in the Image view](docs/user/images/image_generation.png)

The Server view: the model serving and the switch that brought it, every model
the catalog knows with what is on disk and a **Download** or **Load** button, and the running
configuration, for all models or one family, field by field with where each
value comes from ([the Playground](docs/user/playground/index.md)):

![The Server view, after a switch to the image model](docs/user/images/server_config.png)

A model the idle clock unloaded is not an error: the header says so, and the
next message loads it again before it is answered. The picker under the prompt
box says what sending will do first:

![The chat after an idle unload](docs/user/images/playground.png)

## Quick start

### The weights

Twelve artifacts on Hugging Face: eight of the 27B, all carrying the DFlash2
drafter (the three NVFP4 ones 18.07-18.08 GiB, the three for 16 GB cards 12.46 GiB,
the two for 12 GB cards 11.88 GiB), Flash-Next, Qwen4-35B-A3B's two, and the image model:

| | Hugging Face | file |
|---|---|---|
| **Standard** | [`gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer`](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer) | `qwen3_8_27b_nvfp4full-v2.ninfer` |
| **Uncensored** | [`gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer`](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer) | `qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer` |
| **16 GB card** (trellis body, about 3 bits per weight) | [`gpillon/Qwen3.8-27B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-ignis) | `qwen3_8_27b_trellis_sc30-v2.ninfer` |
| **Uncensored, 16 GB card** | [`gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis) | `qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer` |
| **12 GB card** (trellis body, about 2.8 bits per weight) | [`gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis) | `qwen3_8_27b_trellis_ig28-v2.ninfer` |
| **Uncensored, 12 GB card** | [`gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis) | `qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer` |
| **Swift 1.5** (a fine-tune of the 27B; **commercial use above the license's US$1M revenue threshold is not licensed**) | [`gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis) | `qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer` |
| **Swift 1.5, 16 GB card** | [`gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis) | `qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer` |
| **Flash-Next** (125B MoE, 68.2 GiB with its MTP and vision companions) | [`gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis`](https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis) | `qwen3_8_flash_next_trellis_a25-v2.ninfer` |
| **Qwen4-35B-A3B** (35B MoE with 3B active, 25.7 GiB, one `.ignis` file with its MTP head, vision tower and DFlash2 drafter) | [`gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis) | `qwen4_35b_a3b.ignis` |
| **Qwen4-35B-A3B, NVFP4 experts** (the file `qwen4-35b-a3b` fetches on a 32 GB Blackwell card; 31.3 GiB, its MTP head, vision tower and DFlash2 drafter inside) | [`gpillon/Qwen4-35B-A3B-NVFP4-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis) | `qwen4_35b_a3b_nvfp4.ignis` |
| **Image** (Qwen-Image-2.1-Turbo, 15.57 GiB, **non-commercial use only**) | [`gpillon/ignis-image-2.1-turbo`](https://huggingface.co/gpillon/ignis-image-2.1-turbo) | `ignis_image_2_1_turbo-v2.ninfer` |

The server fetches the standard one by itself the first time it starts without
a model (on a 16 GB card, the 16 GB one; on a 12 GB card, the 12 GB one), and checks every file's size and SHA-256 before using it. To download
any of them ahead of time — no GPU needed, `--out <dir>` for a machine with no
network:

```
ignis-server model download qwen3.8-27b
ignis-server model download qwen3.8-27b-abliterated
ignis-server model download qwen3.8-27b-16g
ignis-server model download qwen3.8-27b-abliterated-16g
ignis-server model download qwen3.8-27b-12g
ignis-server model download qwen3.8-27b-abliterated-12g
ignis-server model download swift-1.5-27b
ignis-server model download swift-1.5-27b-16g
ignis-server model download qwen3.8-flash-next
ignis-server model download qwen4-35b-a3b                # the NVFP4 file, 34 GB, on a 32 GB Blackwell card
ignis-server model download qwen4-35b-a3b-trellis-3bpw   # the trellis file's id
ignis-server model download ignis-image-2.1-turbo
```

The uncensored artifact is the standard one with the
[huihui-ai abliteration](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated)
applied: 1,255 of its 1,325 objects are byte-identical, and only the 70 matrices
the abliteration changed are re-encoded. Start it with `--model-id
qwen3.8-27b-abliterated` (fetched like the standard one when it is not on disk),
or `make dev UNCENSORED=1` from a checkout; it is served under that id, so a
client can tell the two apart. On a 16 GB card the same id fetches and serves
the 16 GB one, `qwen3.8-27b-abliterated-16g`: the 16 GB card's artifact with
the same 70 matrices re-quantized from the abliterated weights, about as
faithful to them as the 16 GB artifact is to the standard ones. On a 12 GB
card it fetches and serves the 12 GB one,
`qwen3.8-27b-abliterated-12g`, made the same way from the 12 GB card's
artifact and about as faithful
([the uncensored variant](https://gpillon.github.io/ignis/guides/uncensored/)).
**It does not refuse**, so put the guardrails in the application or tool layer
and do not expose it to untrusted users.

Swift 1.5 is UkisAI's post-training of the 27B, served as `swift-1.5-27b`, and
on a 16 GB card by `swift-1.5-27b-16g`, which answers to that id there. Its
weights are under the Swift Open License v1.0, not Apache-2.0: commercial use
by an organization whose gross revenue, with its affiliates, was US$1,000,000
or more in its last fiscal year needs UkisAI's Swift Enterprise License.
`model download` prints the license before it fetches
([fine-tunes](https://gpillon.github.io/ignis/guides/fine-tunes/)).

### Container

```
podman run --rm --device nvidia.com/gpu=all -p 8000:8000 \
  -v /path/to/models:/models \
  ghcr.io/gpillon/ignis:latest --download-path /models
```

(`docker`: `--gpus all` in place of `--device`.) With no model in that
directory the server fetches one and verifies it. The Playground is then at
<http://127.0.0.1:8000/ui/>.

### From a checkout

```
make doctor          # toolchain, rust target, artifact, web deps
make dev             # build web + kernel + GPU server, then run it
make dev VISION=0    # the same, without the vision tower (the profiles load it; VISION=1 forces it on)
make dev UNCENSORED=1  # the same, on the uncensored (abliterated) weights
make mock            # the same with no GPU, no kernel, no artifact
```

`make` alone lists every target; `make config` prints the exact server command a
run will use.

### A request

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Hello"}],"max_tokens":256}'
```

Full flag table, API surface, model handling, container and release detail:
the **[user guide](https://gpillon.github.io/ignis/)** (its source:
[`docs/user/`](docs/user/README.md)).

Every field of the OpenAI request bodies is honoured, accepted as inert (a
value asking for what the server already does, like `n: 1` or `store: false`),
or refused with a `400` naming it in `param` — never dropped in silence. The
table is in the API reference at `/v1/docs/`.

## What it does not serve

Choices, not gaps — so nobody goes looking for them:

- **Embeddings, or a generic reranker.** Either is a second model on the card;
  the VRAM plan gives the card to one. A classification is `/v1/decide`, read
  off the loaded model's own readout.
- **`/v1/completions`.** A raw prompt skips the chat template the model was
  tuned on, and the turn boundaries reuse is keyed on; chat completions and
  responses cover it.
- **`/v1/batches`.** An offline queue is a storage service, and this server
  holds no request past its connection: send the requests at once, and the
  scheduler batches them.
- **Audio out, and `/v1/audio/translations`.** Nothing here speaks, and the
  speech model transcribes the language it hears; it does not translate.
- **LoRA adapters.** They are trained against BF16 weights, and the checkpoint
  is NVFP4: merge the adapter and re-export the checkpoint instead.
- **A second model on the card.** The VRAM plan is decided at load, for one:
  the server [switches](#models-that-come-and-go) between models by a full
  reload instead. The one exception is the [speech model](#speech-to-text-on-the-cpu-beside-the-card),
  which runs on the CPU and never holds VRAM.

## Building it

Two parts, in this order: the C++/CUDA kernel leaf, then the Rust workspace that
links it.

- **Toolchain** — Rust; MSVC C++ build tools (Windows) or GCC (Linux); the CUDA
  Toolkit (`nvcc`, target `SM120a`); CMake 3.28 or newer (Ubuntu 22.04
  packages 3.22) + Ninja; Node.js for the Playground.
- **Kernel leaf** — `kernel/build.ps1` on Windows, `kernel/build.sh` on Linux.
  Both configure and build into `kernel/build/`, which `crates/*/build.rs` link.
- **Workspace** — `cargo build --release -p ignis-server --features cuda` for
  the real engine; without `--features cuda` (or without an artifact) the server
  runs a deterministic CPU-only mock, which is how protocol and scheduler work
  gets done with no card.

### The repo

| Path | What lives there |
|---|---|
| `crates/core/` | Scheduler, admission, paged KV accounting, request state, host tier. |
| `crates/artifact/` | The `.ninfer` reader: reader, binder, materializer. |
| `crates/runtime/` | Safe wrapper over the step ABI (`CudaLeaf`, decode graphs). |
| `crates/server/` | HTTP, OpenAI schemas, decisions, metrics, telemetry. |
| `crates/logging/` | Structured logging: tracing layers, hotpath lint, trace context. |
| `crates/bench/` | Trace-replay harness, gate and canary runner. |
| `crates/vendor/` | The vendoring tool: manifest, hashes, patch records. |
| `kernel/` | The C++/CUDA leaf: the program and the vendored ops (CMake + nvcc). |
| `web/` | The Playground: React + Vite, embedded into the server at build time. |

`make` wraps all of it. Tests: `cargo test` is workspace-wide, CPU-only and
never touches the GPU; GPU work is checked by a separate explicit profile that
**fails** rather than skips when the card is busy. The 5090 fits one run at a
time — check `make gpu-status` before starting anything on it.

## Documentation

| | |
|---|---|
| [User guide](https://gpillon.github.io/ignis/) | Running it, tuning it, calling it, working on it: install, models, every config field, the API, the Playground, telemetry, troubleshooting, contributing. Its source is [`docs/user/`](docs/user/README.md). |
| [The agent path](docs/user/paths/agent.md) | For an AI agent working for a user: what ignis is, the checks before installing it, the user's choices, starting it, connecting a client. The site's [`llms.txt`](https://gpillon.github.io/ignis/llms.txt) lists every page of the guide as Markdown. |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to report a bug and how a change ships. |
| [`docs/adr/`](docs/adr/) | Every architectural decision, and why it was taken. |
| [`docs/findings/`](docs/findings/README.md) | Durable, evidence-backed measurements. |
| [`docs/agents/`](docs/agents/) | Conventions for agents working in this repo. |
| [`GLOSSARY.md`](GLOSSARY.md) | The glossary. One vocabulary, one meaning per term. |

The OpenAPI description of the HTTP surface is served at `/v1/openapi.json`,
with a browsable reference at `/v1/docs/`.

## Lineage

Ignis started as a branch of [**NInfer**](https://github.com/Neroued/ninfer),
in the fork [`gpillon/ninfer`](https://github.com/gpillon/ninfer), where its
first features were built on top of NInfer's engine. That branch soon showed
its limits. Parts of NInfer did not fit the tool it was meant to become, and
much of what that tool needed was not native to NInfer but lived in other
forks, to be cherry-picked one by one. The branch was becoming more
cherry-picks than work of its own. So rather than keep carrying it, Ignis was
rewritten from scratch, around everything NInfer was missing: its own forward
pass, sequence state, step ABI, scheduler and serving layer, with those
features native instead of picked.

To have a working engine from the start, the rewrite brought NInfer's CUDA
kernels in as they were: the kernel leaf **vendors them verbatim** under a
manifest that pins the reference commit and every file's content hash — a
claim you can diff. The pinned reference is
[`gpillon/ninfer`](https://github.com/gpillon/ninfer), itself downstream of
[`cometkim/ninfer`](https://github.com/cometkim/ninfer) (kernel-perf,
hyperquant KV, NVFP4-full, the original DFlash2 port) →
[`natpate/ninfer-windows`](https://github.com/natpate/ninfer-windows) (the
Windows port) → [`Neroued/ninfer`](https://github.com/Neroued/ninfer) (the
original engine). The `.ninfer` model artifact is still NInfer's format.

The vendored kernels are a starting point, not a destination: one at a time,
where measurement shows one is the bottleneck, it is rewritten. The latest is
the 27B's gated delta net prefill, which now runs on ignis's own kernels on
every card, the RTX 5090 included, where it is 2.4-2.6x faster with the KLD
unmoved ([the finding](docs/findings/2026-11-08-blackwell-gdn-prefill-on-ignis-kernels.md)).
An earlier one is the 27B's prefill attention, which no longer expands the
compressed KV history into BF16 planes before attending: up to 1.02 GB of
device memory freed and cold prefill up to 53% faster. The kernels added for Flash-Next and the image
model, which have no NInfer reference, are our own, or adapted or vendored from
a named, permissively licensed source recorded in `kernel/NOTICE`.

Ignis is **not** a fork or a port of NInfer. It is a rewrite that started from
NInfer's kernels, and is rewriting them in turn.

For the same reason, ignis asks its own forks to send upstream what is not
about their setup, a fix, a feature or a card's figures:
[Working in a fork](docs/user/contributing/forks.md).

## Credits

With thanks to the NInfer project and its contributors:

- **cometkim** — kernel-perf integration (PDL decode chain, split-K prefill,
  per-request error boundary), the DFlash2 base port, the hyperquant KV cache,
  the 1M-context envelope, the NVFP4-full target.
- **Mirko Covizzi** — RTX 5090 Laptop compatibility, MTP adaptive
  verification-width tuning.
- **mr-september** — warmup/readiness decoupling, frontend streaming fixes.
- **dylan (dylanbrodiefafard)** — the RAM KV cache concept, LRU lane eviction,
  the decode CPU-spin fix.
- **Neroued** — the original NInfer engine.

## License

Apache License 2.0.
