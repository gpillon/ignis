# Qwen4-35B-A3B on the RTX 5090: 346 tok/s alone and 770 at eight lanes with its MTP head, a million-token request answered, and 200 tok/s in a 16 GB budget that a plain start refuses

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: core / Qwen4-35B-A3B: decode and time to first token with speculation on and off, its context, a simulated
  16 GB card
- Topic: flash-next
- Related: [GitHub #796](https://github.com/gpillon/ignis/issues/796), [GitHub #807](https://github.com/gpillon/ignis/issues/807),
  [the artifact against its original](2026-12-04-qwen4-35b-a3b-at-3-bits-per-expert-weight.md)
- Superseded by: none
- Summary: RTX 5090, 3-bit artifact: MTP at 2 drafts decodes 346 tok/s alone and 769 at eight lanes (off 210 and 800); a 1,026,982-token request answered; a 16 GB budget decodes 200 tok/s, but only with the expert cache's floor lifted

## Question

Which lanes, context, prefill chunk and speculation does the `rtx5090` profile give Qwen4-35B-A3B, and can a 16 GB card
use the model?

## Evidence

**The runs.** `make bench-qwen4 MODEL=qwen4-35b-a3b ARTIFACT=qwen4_35b_a3b_trellis_3p0-v2.ninfer` on a43c0c0c
(`ignis-server.exe` sha256 `eb71cb03cd09`), the RTX 5090 of a PCIe Gen 3 x16 host (Windows), hq-e8-2b KV. It ran twice:
with the whole n-gram table in RAM (`--qwen435ba3b-ngram-hot-bytes auto`, 11.5 GB), and with the 1 GiB default, the rest
read from NVMe. Every launch had eight lanes but the 16 GB ones.

| Measure | Table in RAM, off | Table in RAM, MTP 2 | Table on disk, off | Table on disk, MTP 2 |
|---|---:|---:|---:|---:|
| decode alone, tok/s | 209.7 | 346.1 | 202.5 | 331.3 |
| decode, 2 lanes together | 359.5 | 518.9 | 343.2 | 483.0 |
| decode, 4 lanes together | 556.1 | 678.9 | 530.0 | 616.2 |
| decode, 8 lanes together | 799.6 | 769.1 | 758.6 | 717.1 |
| first token of 8,192 tokens, alone, s | 1.08 | 1.12 | 1.95 | 1.97 |
| first token of 65,536 tokens, alone, s | 8.83 | 9.17 | 14.88 | 15.27 |

84% of the drafts were accepted in both runs. The scenario's decode prompts are code. The columns have a prefill chunk of 1,024 tokens. Chunks of 2,048, 4,096
and 8,192 gave the 8K prompt's first token in 0.97, 0.96 and 0.95 s, and the 64K one's in 7.99, 7.74 and 7.68 s (table in
RAM, speculation off).

Code and prose apart, at one lane and greedy (`flash_next_mtp_bench`, tok/s, the range of two runs):

| Window | Code | Prose |
|---|---:|---:|
| speculation off | 184-193 | 201-202 |
| 1 | 270-281 | 262 |
| 2 | 287-291 | 241-254 |
| 3 | 261-275 | 230-243 |
| 7 | 186-188 | 133-224 |

**The context.** With speculation off, a request of 1,026,982 tokens was answered on a load of 1,048,576: its first token took 195 s with the
table in RAM and 256 s with it on disk, and it decoded at 111.5 and 109.6 tok/s.

**A simulated 16 GB card** (a VRAM budget on the same card, one lane, speculation off). The experts take 11.3 GiB in all,
under the expert cache's floor of 12 GiB, so a load that cannot hold them all is refused unless
`--vram-allow-expert-cache-below-floor` is given, as the scenario gives it:

| Measure | Context 131,072 | Context 1,048,576 |
|---|---:|---:|
| experts kept in RAM, off the card | 11% | 53% |
| decode alone, tok/s | 200.4 | 153.3 |
| free RAM needed, GiB, 1 GiB of n-gram table | 18.9 | 18.9 |
| free RAM needed, GiB, whole n-gram table | 28.7 | 28.7 |

Its verdict is **usable** with that flag: at a context of 131,072 tokens it decodes 200.4 tok/s, above the 20 asked for, and needs 18.9
GiB of free RAM, under the 24 allowed. With the whole table in RAM it needs 28.7 GiB, over them.

## Finding

Observed:

- **Speculation.** MTP at a window of 2 decodes 1.65x, 1.44x and 1.22x speculation off at one, two and four lanes, and
  0.96x at eight, where the row budget leaves nothing to draft. The scenario's rule (1.03x alone and at least 0.97x
  everywhere) therefore says off.
- **Lanes.** Eight together give the most, 799.6 tok/s.
- **Prefill chunk.** 2,048 is the smallest within 10% of the best first token at both prompt lengths; 8,192 is 2-4% faster.
- **The n-gram table in RAM** takes 40-45% off the first token of a prompt alone, and decode runs 4-10% faster.
- **A million-token context** loads and answers.
- **A 16 GB budget** holds the model at a usable speed, with the expert cache's floor lifted by a flag.

Inferred:

- The rule's margin at eight lanes is the MTP head's cost on a round that drafts nothing. A developer's machine runs one
  to four requests, where it gains 22% to 65%, so the profile keeps speculation on.

## Implications

- The `rtx5090` profile's `qwen435ba3b` values: a context of 1,048,576, a prefill chunk of 2,048, 8 lanes and MTP at 2
  drafts. The rule's own verdict was off: the profile departs from it for the
  reason above.
- Every built-in profile holds the whole n-gram table in RAM where the host has room (`ngram.hot_bytes: auto`, the
  owner's decision), which a host with less free RAM than that takes partly.

## Limits and unknowns

- The 16 GB figures are a budget on the RTX 5090, behind its own link and memory, not a 16 GB card's. A plain start on
  one is refused today; whether the floor should know this model's smaller experts is the next phase's question.
- The verdict for the whole-table load is the plan's free RAM, not a start refused: `auto` takes what is left, so a host
  with 24 GiB free starts on a smaller table.
- The prefill chunk of 8,192 is not settled: it is 2-4% faster, and the owner has not decided on its VRAM.

## Follow-ups

- [GitHub #808](https://github.com/gpillon/ignis/issues/808): the artifact's upload, the owner's.
