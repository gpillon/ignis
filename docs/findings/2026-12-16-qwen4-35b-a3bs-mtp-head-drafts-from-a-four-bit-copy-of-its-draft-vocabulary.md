# Qwen4-35B-A3B's MTP head drafts from a four-bit copy of its draft vocabulary: a step's head takes 70 us where it took 125 and the drafts stay the FP8 rows', because the copy's best rows are scored again on them

- Kind: experiment
- Status: current
- Observed: 2026-12-16
- Last verified: 2026-12-16
- Scope: kernel / the MTP head's chain step on Flash-Next's program (`flash_next/draft_copy.cu`,
  `flash_next/draft_vocab.cu`) with Qwen4-35B-A3B's list
- Topic: flash-next
- Related: [GitHub #977](https://github.com/gpillon/ignis/issues/977), [GitHub #975](https://github.com/gpillon/ignis/issues/975),
  [ADR 0111](../adr/0111-qwen4-35b-a3bs-drafting-head-scores-a-draft-vocabulary-built-into-the-program.md),
  [the draft vocabulary](2026-12-05-qwen4-35b-a3bs-drafting-head-on-a-draft-vocabulary.md),
  [the draft length](2026-12-06-qwen4-35b-a3bs-mtp-head-drafts-as-many-as-pay.md),
  [fewer bits for the verify round's readers](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-on-fewer-bits-each-candidate-gated.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B's MTP head: ranking the list on 4-bit rows and scoring the 16 best on FP8 takes 70 us a step for 125, 2.866 tokens a round for 2.863; 4 bits alone move 8% of picks; 3 bits are not worth it

## Question

Each step of the MTP head's chain, up to seven a round, scores 81,878 rows of the FP8 head, 168 MB. Can a copy on fewer
bits, read by the drafting alone, name the same drafts and state the same chance, which the draft length reads
(ADR 0112), in less time? #821 dropped a 4.5-bit head and a screened head for the verify round's readers, whose text
would move; a draft only proposes.

## Evidence

RTX 5090, sm_120a, `qwen4_35b_a3b_nvfp4.ignis`, hq-e8-2b, one lane, greedy, under the GPU lock, other agents compiling on
the host. 29 texts: the 16 of `qwen4_mtp_lengths` and 13 requests written for this (code, chat, JSON, Italian, prose,
German, one with thinking).

**The gate, before any kernel.** Every input of the list's head was kept over 256 tokens a text at 7 drafts, all
verified (16,282 rows), and every fourth scored on the host by each form, a uniform code with a scale a row, the step of
least squared error. "In 16": the FP8 rows' best is among the form's 16 best. "Chance": its distance from the FP8 rows',
with those 16 rows' logits from FP8 in the last two columns.

| form | bytes | the same pick alone | in 8 | in 16 | in 32 | chance alone, mean distance (p99) | with 16 from FP8 | p99 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 4 bits | 84 MB | 91.7% | 99.95% | 100% | 100% | 0.038 (0.232) | 0.0012 | 0.009 |
| 3 bits | 63 MB | 85.5% | 99.75% | 99.90% | 99.98% | 0.068 (0.387) | 0.0042 | 0.031 |
| 2 bits | 42 MB | 75.9% | 96.9% | 98.7% | 99.5% | 0.116 (0.590) | 0.0164 | 0.126 |

A scale a column besides changes little (4 bits 91.8% alone, 2 bits 99.2% in 16).

**The step.** The whole of it, scores to pick and chance, eager, CUDA events, median of 30, the two routes by turns, on
the kept inputs and the file's head. "Cold": 2.5 GB written before it. "Chain": seven steps in a row with a 24 MB copy
(48 MB touched) before each.

| us | 1 row, cold | 2 | 3 | 4 | 8 | chain, steps 3 to 7 |
|---|--:|--:|--:|--:|--:|--:|
| FP8 rows | 132.2 | 132.2 | 134.4 | 140.2 | 144.6 | 123.5-124.5 |
| 4-bit copy | 73.5 | 77.5 | 77.9 | 81.6 | 100.1 | 69.2-71.3 |
| of it, the copy's rows / the selection / the 16 rows on FP8 | 59.3 / 5.7 / 8.2 | 61.1 / 7.8 / 8.2 | 61.5 / 7.8 / 8.2 | 63.1 / 9.8 / 8.2 | 77.4 / 14.0 / 8.2 | |

The same picks as the FP8 rows on 3,200 of 3,200 inputs, the chance 0.0008 away on average and 0.014 at most, and a row
alone gives its bits at eight rows (400 of 400).

**In the engine** (`qwen4_mtp_lengths`, 7 drafts, 192 tokens a text, the chain stopped and the verify cut by the served
costs, 0.2 a column and 0.066 a step), the same build with and without the copy:

| texts | FP8 rows, tokens a round (drafts verified) | 4-bit copy |
|---|--:|--:|
| code, 9 | 3.815 (3.72) | 3.815 (3.72) |
| chat, 9 | 2.861 (2.89) | 2.861 (2.89) |
| prose, 6 | 2.380 (2.07) | 2.380 (2.07) |
| JSON, 2 | 4.861 (4.54) | 4.923 (4.62) |
| Italian, 2 | 1.803 (1.78) | 1.803 (1.78) |
| German, 1 | 1.714 (1.61) | 1.730 (1.64) |
| all 29 | 2.863 (2.75) | 2.866 (2.76) |

All 29 texts are the same, token for token. Of the 1,713 rounds up to each text's first difference, 1,709 hand on the
same drafts.

**What lost.**
- Sixteen best by draining sorted lists, of slices of 2,048 rows and then of their lists: 20 and 16 us where the two
  kernels now take 5.7 and 8.2. A slice of 512 rows keeps 4, and the last kernel halves a distance from the best
  twelve times, counting the rows within it. With slices of neighbouring rows the 4 kept lost 0.27% of the picks:
  the list starts with the commonest tokens, often a step's best together. Striding the slices over the list lost none.
- 3 bits (a 2-bit and a 1-bit plane): 64 us a chain step with 32 rows scored again, against 70, but 145 at eight rows
  against 100, the decode's two more shifts and merges a weight, and twice the distance in chance.
- Two rows a warp: 112.6 us against 77.5 for the copy's rows at eight tokens. Fewer, more or wider blocks: none faster.

**Served**, one request at a time, the two builds alternated A B B A, medians: 8 runs of each fixture a build (the
structured text at temperature 0, conversation and prose at 0.6) and recorded agent requests (temperature 0, and
temperature 1 at top-p 0.95 and top-k 20), #980's build before and this change after, while other
builds ran on the host:

| text | before, tok/s | after | a round, ms | after |
|---|--:|--:|--:|--:|
| structured | 930 | 981 | 8.19 | 7.76 |
| conversation | 510 | 530 | 5.10 | 4.91 |
| prose | 408 | 420 | 4.70 | 4.56 |
| agent requests, temperature 0 | 723 | 758 | 5.20 | 4.96 |
| agent requests, temperature 1 | 584 | 595 | 5.04 | 4.89 |

The fixtures' texts are the same by hash.

## Finding

Observed: four bits with a scale a row rank the list well enough that the FP8 rows' best was in the copy's 16 best on
every input tried, and not well enough to be the draft or the chance themselves. Scoring those 16 again on the FP8 rows
costs 8 us and gives both back. A chain step's head goes from about 125 to 70 us, the tokens a round stay.

Inferred: about 0.38 ms less a round of seven steps. The copy's rows stream at about 1.4 TB/s of the card's 1.8, so
the ticket's aim of 50 us a step for the whole head is not met, and four bits cannot meet it: 84 MB alone take 47.

## Implications

- The copy is a Qwen4-35B-A3B MTP load's: 84 MB on the plan's drafter line, made on the card at load in under 10 ms.
- DFlash2 stays on the FP8 rows: one pass a round, 16 candidates out of it, so at most a seventh of the gain.

## Limits and unknowns

- The step was not timed inside its graph.
- A head in the six-bit form (#881) takes no copy: it drafts from its own rows, as before.
- Japanese, which the list holds least, was not among the texts of the gate. In the drafting suite's test
  (`on_the_draft_vocabulary_both_drafters_keep_the_text`, 2 drafts) its request takes 1.78 tokens a round on the copy and
  1.79 on the FP8 rows with the context rows, a load that takes no copy.
- Two to eight rows were timed, and eight held to one row's bits, in the bench; the engine's comparison ran one lane.

## Follow-ups

- None. Raw material: `.scratch/977/` of the ticket's worktree (`forms.py`, `forms2.py`, `bench3.cu`, `three.py`, `cmp.py`,
  `r3.log` to `r6.log`).
