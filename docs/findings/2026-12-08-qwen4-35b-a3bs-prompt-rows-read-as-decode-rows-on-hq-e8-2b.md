# Qwen4-35B-A3B's prompt rows on hq-e8-2b read each key as the decode row at their position does: a prompt's bits no longer depend on where its chunks are cut, and the prompt route's KLD rises 1.092x, to the writing route's

- Kind: experiment
- Status: corrected
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: kernel / Qwen4-35B-A3B's QSA attention in a prompt chunk on hq-e8-2b (`kernel/src/flash_next/qsa_sparse.cu`,
  `qsa.cu`), and the split of a narrow prompt chunk's rows on every KV format; the RTX 5090
- Topic: flash-next
- Related: [GitHub #891](https://github.com/gpillon/ignis/issues/891), [GitHub #880](https://github.com/gpillon/ignis/issues/880),
  [GitHub #838](https://github.com/gpillon/ignis/issues/838),
  [the dense prompt matrices on FP8 activations](2026-12-07-qwen4-35b-a3bs-dense-prompt-matrices-on-fp8-activations.md),
  [the quality baseline of the 0.11.3 beta](2026-12-07-qwen4-35b-a3bs-quality-baseline-of-the-writing-route-on-the-0-11-3-beta.md),
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)
- Superseded by: none
- Corrected by: [a last chunk under 64 rows reads otherwise](2026-12-25-a-qwen4-35b-a3b-prompt-cut-under-64-rows-from-its-end-reads-otherwise.md)
- Summary: RTX 5090, Qwen4-35B-A3B, hq-e8-2b: prompt rows read keys as decode rows do; cuts to chunks of 64+ rows move no bit; prompt KLD 0.058110 -> 0.063446 (1.092x, accepted as the baseline); attention layer +9.5% at 2,048 tokens, +0.7% at 65K

## Question

On hq-e8-2b a Qwen4-35B-A3B prompt's last logits and state moved with where its chunks were cut (#880's review): a
chunk read its own rows' keys as it computed them and an earlier chunk's as the cache held them, so a key's value
depended on which chunk computed it. Which read makes a prompt's bits independent of its cuts, what does it cost the
attention of a long prompt, and what does it do to the prompt route's quality?

## Evidence

**The rule.** A decode row at position q reads its own key as it computed it, the 32 sinks and the keys of
[q - 512, q) from the residual window (the append's rotation and BF16 rounding, un-rotated) where their ring bit is
set, and every other key from the codec (#838 made a verify round's later columns read so too). A prompt row now
reads the same, whichever chunk computed the key: its own key plain; a key of its own chunk within 512 before it
through the ring's round trip; an earlier chunk's from the side planes or the codec as a decode row would; every older
key from the codec, its own chunk's included. The call decodes its window rows before its append (which rewrites
the ring slots they come from) and its far rows after it; one split a row at any width. Flash-Next keeps its rule.

**Cuts.** `qwen4_prompt_cuts_gpu` prefills a 6,464-token prompt under the served cut (2,048-token chunks) and under
five others, on four loads (BF16 or FP8 prompt activations, BF16 or hq-e8-2b KV), against the BF16 load on BF16 KV as
control. Before the change (`.scratch` red run): on hq-e8-2b every cut moved 226,048 to 243,816 of the 248,320 last
logits, on both activations; on BF16 KV the cut with a 64-token last chunk moved 237,444 of them. After: the 256-token
spans, the reused prefix and the 64-token last chunk move no logit and no state byte on any of the four loads. The
cut off the 64-token GDN grid and the 5-token last chunk still move on every load, the control included.

**The narrow chunk.** A call of 9 to 127 rows split each row's list over several CTAs and merged them (2 to 4 splits
at 64 rows), other bits than the one split of a wider call: that was the 64-token chunk's move on BF16 KV. Qwen4's
prompt calls past 8 rows now take one split at any width. The kernel test's cuts arm shows it on Flash-Next, which
keeps the old split: its BF16 stores move exactly the 44 and 80 rows of its 9- to 41-row chunks.

**Kernel tests.** `ignis_kernel_flash_next_qsa_qwen4_test`: a 2,700-token prompt cut three ways (chunks of 9 to 899
rows, ending inside earlier windows) gives every output row and every store plane bit for bit on both KV formats; a
560-row prompt call's rows read, for 160 sampled rows, every listed key bit for bit as the 560 one-row decode calls at
their positions read it. Flash-Next's build of the same arm moves 2,380 and 2,060 rows on hq-e8-2b.
`ignis_kernel_flash_next_sparse_attention_qwen4_test`'s prompt arm: a dense call's Dense form (below) gives its
PerRow form's output bit for bit at 1, 7, 64, 257 and 2,048 rows, from positions 0, 1,021 and 3, every copy of a key
(its own row, its window row, its far row) holding values of its own.

**Cost** (`ignis_kernel_flash_next_layers_bench qwen4-35b-a3b`, a 65,536-token prompt in 32 chunks of 2,048 on
hq-e8-2b, each chunk's two forms alternated five times, the sums of their medians; run in a quiet window, no build
on the host):

| | Before | After | |
|---|---:|---|---|
| the attention layer (`qsa::run`) | 88.37 ms | 89.71 ms | +1.51% |
| the attention alone (hq rows' decode, append, attend) | 64.51 ms | 65.94 ms | +2.22% |
| its first chunk (dense), the layer | 1,067 us | 1,763 us | +696 us |
| its first chunk (dense), the attention alone | 349 us | 1,017 us | +668 us |

Three earlier runs outside a quiet window read the layer +0.42% to +1.07%, the attention alone +2.33% to +4.12%. The
first chunk, 2,048 rows of at most 2,051 keys, ran on the dense kernel (64 rows a CTA sharing each K/V tile) and now
runs each row on its own CTA; the other chunks decode 1,536 more codec rows (their own keys more than 512 back) and
round-trip 2,048 rows through the ring. Over Qwen4-35B-A3B's 10 attention layers that is about 13 ms more on a
65,536-token prompt (0.3% of its 5.02 s of GPU time on the
[0.11.3 beta](2026-12-07-qwen4-35b-a3bs-written-token-and-prompt-by-stage-on-the-0-11-3-beta.md)), and about 7 ms
more on a prompt of 2,048 tokens or fewer, which is all dense first chunk (about 5% of a 2,048-token chunk's 152 ms).

**The Dense form** (#891's follow-up). A dense chunk's rows share each K/V tile again: `attend_prompt`'s Dense form
runs 8 positions of the call a CTA on one KV head, two positions a warp (their 8 query heads each, the MMA's 16 rows),
and gives each row the copy the PerRow form gives it. A pair's rows read different copies only of their own two keys
and of the key 512 before the first; that 8-key block is computed for each row apart. Each step is the PerRow form's
on its operands in its order, the BF16 weights of a 32-key tile summed as its shuffles sum them. A listed chunk keeps
the PerRow form. The same bench, each call's three forms alternated five times, the medians (a quiet window, no build
on the host):

| | 0.11.3's rule | PerRow | Dense |
|---|---:|---:|---:|
| 512 tokens (one dense chunk), the layer | 314.7 us | 344.7 us, +9.5% | 338.0 us, +7.4% |
| 512 tokens, the attention alone | 64.0 us | 101.9 us | 92.7 us |
| 2,048 tokens (one dense chunk), the layer | 1,072.7 us | 1,763.1 us, +64.4% | 1,174.8 us, +9.5% |
| 2,048 tokens, the attention alone | 346.1 us | 1,020.6 us | 444.3 us, +28.4% |
| 65,536 tokens in chunks of 2,048, the layer | 89.17 ms | 90.54 ms, +1.53% | 89.83 ms, +0.73% |
| 65,536 tokens, the attention alone | 65.07 ms | 66.57 ms, +2.30% | 65.91 ms, +1.29% |

Of a 2,048-token prompt's 102 us more, the decode and append of the rows read take 12.5 us (38.2 to 50.7 us) and the
Dense kernel 86 us more than the dense kernel (308 to 394 us). Over the 10 attention layers: about 1.0 ms more on a
2,048-token prompt (0.7% of its chunk), 0.23 ms on a 512-token one, 6.6 ms on a 65,536-token one. A first build of
the form differed in two ways, its V tile copied during the tile's scores rather than a tile ahead and its softmax's
sum taking a third more shuffles; in a window with builds on the host it read at 2,048 tokens 1,194.5 us the layer and
456.4 us the attention alone, 1.7% and 2.7% more.

**Quality** (`qwen4_kld`, 197,440 positions, against BF16 reference logits; KL in nats, top-1 in percent; before is
the [0.11.3 beta's baseline](2026-12-07-qwen4-35b-a3bs-quality-baseline-of-the-writing-route-on-the-0-11-3-beta.md),
which no kernel change since moved):

| Set, domain | Prompt hq-e8-2b before | After | Ratio | Top-1 |
|---|---|---|---:|---:|
| test2048 chat | 0.018333, 95.68 | 0.023758, 95.36 | 1.296x | -0.32 |
| test2048 code | 0.033008, 93.45 | 0.041052, 92.71 | 1.244x | -0.75 |
| test2048 de | 0.159442, 84.27 | 0.160511, 84.26 | 1.007x | -0.01 |
| test2048 en | 0.066542, 88.94 | 0.074406, 88.08 | 1.118x | -0.85 |
| test2048 it | 0.067620, 90.03 | 0.068381, 89.39 | 1.011x | -0.65 |
| test2048 ja | 0.201999, 79.64 | 0.205730, 79.08 | 1.018x | -0.56 |
| test2048 math | 0.069728, 92.98 | 0.071159, 93.00 | 1.021x | +0.02 |
| test2048 mmlu | 0.041325, 93.01 | 0.042500, 93.03 | 1.028x | +0.02 |
| test2048 prose | 0.048607, 88.62 | 0.062304, 87.54 | 1.282x | -1.07 |
| test2048 py | 0.036334, 97.07 | 0.039368, 96.78 | 1.084x | -0.29 |
| test2048 zh | 0.067453, 86.70 | 0.070955, 85.88 | 1.052x | -0.82 |
| test2048 pooled | 0.063899, 91.03 | 0.066838, 90.75 | 1.046x | -0.28 |
| long8192 code | 0.040306, 92.10 | 0.049898, 91.32 | 1.238x | -0.78 |
| long8192 prose | 0.052610, 90.15 | 0.063339, 89.41 | 1.204x | -0.74 |
| long8192 pooled | 0.046458, 91.13 | 0.056618, 90.37 | 1.219x | -0.76 |
| **all positions** | **0.058110, 91.06** | **0.063446, 90.63** | **1.092x** | **-0.44** |

Three cells read the baseline in every domain to the last digit, on this build: the prompt route on BF16 KV
(0.053829, 91.50) and the writing route, decode at 4 lanes, on both formats (0.063671, 90.63 on hq-e8-2b; 0.053957,
91.45 on BF16 KV). So the baseline holds on this base, and a decode row reads as it did.

**#880's FP8 prompt activations, measured again on hq-e8-2b** (`--prefill-dense-activations fp8`) against the new
prompt cell: 0.063446 to 0.066413 over all positions, 1.047x, top-1 -0.22 points, no domain past 1.10x (the 2,048-token
code highest, 1.094x; prose 1.007x). Against the old rule it read 1.046x, -0.28 points, prose 1.105x.

## Finding

1. **A prompt's bits no longer depend on its cuts on hq-e8-2b**, for cuts of chunks wider than 8 rows on the GDN's
   64-token grid (observed: the real-artifact test and the kernel test, bit for bit).
   *2026-12-25: the last chunk must hold 64 rows or more. One of 9 to 63, on the grid, runs the GDN's recurrent
   kernel and moves the bits ([#1032](2026-12-25-a-qwen4-35b-a3b-prompt-cut-under-64-rows-from-its-end-reads-otherwise.md)).*
2. **The prompt route now reads what the writing route reads.** Observed: its KLD over all positions, 0.063446,
   is within 0.4% of the writing route's 0.063671 on the same baseline (test2048 0.066838 against 0.067326, long8192
   0.056618 against 0.056312). Inferred: the old figure, 0.058110, was lower because a 2,048-token window was one
   chunk whose rows read every key of their chunk plain (its test2048 cells read BF16 KV's to the last digit), a read
   no decode row has. Those plain reads also built the prompt's stored state and its last logit, so the rise is a
   real loss on the prompt's own positions, not only a change of what the metric reads.
3. **Under the quality rule the move fails**: 1.092x pooled (the rule: at most 1.05x), top-1 -0.44 points (within
   0.5), and seven domains past 1.10x (chat, code, en and prose at 2,048 tokens, both long8192 domains and their
   pool). The rule names the owner for it. The owner accepted it on 2026-12-08: the prompt route's baseline on
   hq-e8-2b is 0.063446 now.
4. **The cost is past 2% of the attention on short prompts**: on the Dense form, +9.5% of the attention layer on a
   2,048-token prompt and +7.4% on a 512-token one (about 1.0 and 0.23 ms a prompt; the PerRow form's +64%, about
   7 ms, is won back but for these), +0.7% of the layer on a 65,536-token prompt (1.3% of the attention alone,
   0.1% of the prompt). Where the Dense kernel's 86 us more go is not measured (Limits).

## Implications

A prompt's bits, and so its answer, no longer depend on how the server cut it (a prefix reused from the cache, a
chunk narrowed while a lane decodes). *2026-12-25: it still does where the
last chunk is under 64 rows, as a decision's prefix leaves it ([#1032](2026-12-25-a-qwen4-35b-a3b-prompt-cut-under-64-rows-from-its-end-reads-otherwise.md)).* The price is the prompt route's quality on hq-e8-2b, now the writing route's;
the quality rule's limit is passed, and the owner accepted it. Every later prompt-route ratio on hq-e8-2b, #880's
FP8 activations among them, is measured against the new figure.

## Limits and unknowns

- A chunk of 8 rows or fewer takes the GEMV's projections and a 1-row chunk the decode call's attention; a cut off
  the GDN's 64-token grid moves the recurrence. Those cuts move the bits on every load, the control included.
- The routes agree on what a row reads, not on its arithmetic: a prompt row runs one split on the Staged walk, a
  decode row 65 splits on the PerTile walk and the combine.
- Flash-Next has the same cut dependence on hq-e8-2b and the narrow chunk's split on every KV (the kernel test prints
  it); the 27B's prompt route (`hq_prompt_keys.cuh`: the call's rows as the ring returns them, the window before the
  call, the codec older) has it at the window's edge. Neither changed here.
- Inferred, not measured: the tokens written after a prompt read the cache through the decode rule in both builds;
  what changes for them is the prompt's state built under the new reads. No cell here measures a written token's
  quality after a prefilled prompt, before or after.
- A prompt call always carries one lane (`program_prefill`, the trunk and the MTP head); a call of more lanes and
  more than one token would keep the old rule.
- The cost had two known alternatives: a dense form for a dense chunk, each row of a CTA choosing the window's or the
  codec's copy of a key, is built (the Dense form); decoding only the listed keys' rows instead of every visible row
  is not.
- Where the Dense kernel's 86 us more than the dense kernel's go, on a 2,048-token prompt, is not measured: copying V
  a tile ahead and a third fewer shuffles in its softmax, together, moved it by at most 3%. Observed: it holds 255
  registers and 168 bytes of stack a thread, the dense kernel 223 and 16; it runs the PerRow form's softmax steps on
  each 32-key tile (its BF16 weights, their sum in its order), where the dense kernel keeps a lane's sum and adds the
  quad's once at the end.

## Follow-ups

- The Dense form's gap to the dense kernel on prompts of 2,048 tokens or fewer (+9.5% of the layer, against a goal
  of 2%): the Dense kernel's 86 us, where they go not measured, and the 12.5 us decode and append.
- Decoding only the listed keys' rows of a listed chunk.
