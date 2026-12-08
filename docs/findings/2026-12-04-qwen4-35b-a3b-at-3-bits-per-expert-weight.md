# Qwen4-35B-A3B at 3 bits per expert weight is as close to its original as the conversion says, and the engine adds nothing to it

- Kind: experiment
- Status: current
- Observed: 2026-12-04
- Last verified: 2026-12-05
- Scope: converter / Qwen4-35B-A3B: the trellis artifact's distance from the original, per domain, and the engine's on
  top of it; its size in VRAM
- Topic: flash-next
- Related: [GitHub #796](https://github.com/gpillon/ignis/issues/796), [GitHub #801](https://github.com/gpillon/ignis/issues/801),
  [GitHub #804](https://github.com/gpillon/ignis/issues/804),
  [ADR 0108](../adr/0108-qwen4-35b-a3bs-experts-are-trellis-at-3-bits-on-every-card-and-nvfp4-in-a-second-file-on-blackwell-cards-of-32-gb-and-more.md)
- Superseded by: none
- Summary: Qwen4-35B-A3B trellis-coded at 3.0 bits: MMLU-Pro proxy 58.7% against the original's 58.0%, KLD 0.02 (chat) to 0.23 nats (Japanese), and ignis on an RTX 5090 adds nothing to it on BF16 KV; 14.3 GiB of weights in VRAM

## Question

How far is the artifact made for #801 from the original checkpoint, does the engine add an error of its own, and how much
VRAM do its weights take beside the 14.6 GiB the spec computed?

## Evidence

**The conversion.** `convert.py run --model qwen4-35b-a3b` on 2f1a8f12, reading `Qwen/Qwen4-35B-A3B` at 849378c8 from
the network and from files downloaded beside it, each checked against the hub's SHA-256, with no whole local copy. The
experts' rates are 2.9996 (gate and up) and 2.9994 (down) bits a weight. `convert.py verify` decoded 320 projections from
the packed container, bit-identical to the pass.

**The quantized model against the original**, on the conversion's held-out test windows (exact KLD in nats, the share of
positions with the same top token, and the KLD of the same model with only its non-expert weights in FP8):

| Domain | KLD | Same top token | FP8 alone |
|---|---:|---:|---:|
| chat | 0.0185 | 95.7% | 0.0124 |
| code | 0.0364 | 93.3% | 0.0249 |
| py | 0.0383 | 97.0% | 0.0148 |
| mmlu | 0.0447 | 92.9% | 0.0214 |
| prose | 0.0576 | 88.3% | 0.0380 |
| math | 0.0712 | 93.1% | 0.0419 |
| it | 0.0723 | 90.0% | 0.0325 |
| en | 0.0747 | 88.6% | 0.0367 |
| zh | 0.0795 | 86.3% | 0.0361 |
| de | 0.1748 | 84.2% | 0.0395 |
| ja | 0.2304 | 79.2% | 0.0455 |

MMLU-Pro proxy (281 questions): original 58.0%, quantized 58.7% (8 lost, 10 gained, p = 0.81).

**The engine on top.** `qwen4_acceptance_gpu` on the RTX 5090 (BF16 KV, every expert in VRAM) scored the same windows
with the top-64 scorer: its KLD is the quantization's own within 0.003 nats in every domain, on the 2048-token and the
8192-token windows (code 0.0282 against 0.0281, prose 0.0389 against 0.0390), and 98.0% of the teacher-forced picks agree
with the quantized reference.

**On hq-e8-2b KV**, the served default, the same test (its KV format changed for one run, nothing judged) read code 0.0403
and prose 0.0526 on the 8192-token windows, 0.012 and 0.014 nats above BF16 KV and above the rule's limits (0.0381 and
0.0490), which are set for BF16 KV. The 2048-token windows read the same to the last digit on both formats.

**hq-e8-2b against BF16 KV on long texts**: the same engine on both formats, on six windows of this repository's code and
documentation (four of 32,768 tokens, two of 65,536), every 32nd position, top-64 KL in nats and the share of positions
that keep the same top token:

| Depth | KL | Same top token |
|---|---:|---:|
| 0-2K, inside the first prefill chunk | 0.0000 | 100.0% |
| 2-8K | 0.0288 | 94.4% |
| 8-16K | 0.0343 | 93.6% |
| 16-32K | 0.0360 | 93.8% |
| 32-48K | 0.0346 | 93.8% |
| 48-64K | 0.0341 | 93.1% |

**Its size in VRAM.** The served load's plan states 3,211,771,392 bytes of non-expert weights and 12,130,058,240 of
experts: 15,341,829,632 bytes, 14.3 GiB, with the MTP head and without the vision tower. The spec computed 14.6 GiB with
the vision tower in it.

**The calibration corpus** was not tokenized again: each chunk gives the same ids under Qwen4's tokenizer as under
Flash-Next's.

## Finding

Observed:

- The 3-bit artifact keeps the original's MMLU-Pro proxy score, within its noise.
- Its distance from the original is smallest in chat and largest in German and Japanese.
- The engine reproduces the quantized reference: an answer that goes wrong on BF16 KV is the model's or its
  quantization's, not the engine's arithmetic.

Inferred: with only its non-expert weights in FP8 the model is already 0.012-0.046 nats from the original, half of the
whole distance in English and two thirds in prose and code, so more bits for the experts alone cannot recover that part.

## Implications

- The artifact is the one #804 to #809 build on.
- The FP8 non-expert weights are the cheaper lever if the KLD must fall: 2.99 GiB of them, the MTP head included.
- The served KV format is a second source of distance beside the weights, on prompts longer than one prefill chunk. It
  does not grow with the depth, up to 64K tokens.

## Limits and unknowns

- The MMLU-Pro proxy reads one letter after a prompt and is no benchmark score.
- The quality rule is held on BF16 KV, and no window scored against the original is longer than 8192 tokens.
- The long-text comparison is of one KV format with the other, not with the original: an error common to both would not
  show. Nothing was measured past 64K tokens.

## Follow-ups

- [GitHub #807](https://github.com/gpillon/ignis/issues/807): the speed and the defaults.
