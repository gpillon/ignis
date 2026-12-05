# Qwen4-35B-A3B's drafting head on a draft vocabulary: the head was 58% of the MTP head's drafting graph, a list of a third of its rows keeps the drafts, and the conversion corpus alone is too narrow a list

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: kernel / the MTP head's and DFlash2's draft steps on Flash-Next's program (`flash_next/draft_vocab.cu`,
  `flash_next/speculative.cu`, `flash_next/dflash2.cu`) and Qwen4-35B-A3B's list (`crates/core/src/draft_vocab.rs`)
- Topic: flash-next
- Related: [GitHub #829](https://github.com/gpillon/ignis/issues/829), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [ADR 0111](../adr/0111-qwen4-35b-a3bs-drafting-head-scores-a-draft-vocabulary-built-into-the-program.md),
  [ADR 0110](../adr/0110-qwen4-35b-a3b-has-two-drafters-its-mtp-head-by-default-which-the-recorded-agent-requests-chose.md),
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B: the head was 599 of an MTP drafting graph's 1,041 us and 315 of DFlash2's 944; on a list of 81,878 ids, 208 and 108 us, the drafts within 2.5% of the whole head's

## Question

#829 part 1: a draft step of Qwen4-35B-A3B's MTP head or DFlash2 drafter read all 248,320 rows of the target's
FP8 head (509 MB) to pick its drafts. How much of a token is that, how does another open-source engine make the same
step cheap, and what list of rows keeps the drafts while it reads fewer bytes?

## Evidence

**The stages.** Release servers of 810-integration 554f9a5f (before) and #829's df52caec (after), each under
`nsys profile --trace=cuda --cuda-graph-trace=node`, `--profile rtx5090`, hq-e8-2b, one request at a time, six greedy
256-token chat requests (code, conversation, Italian, JSON, German, Japanese). Kernel time sums, median a round; a
graph's span is inflated by the node trace (a plain round reads 4.65 ms traced against about 3.5 ms untraced), so the
sums are the figures. Another session's cargo build ran beside some captures (a CPU load; GPU kernel times move
little).

| us a round (median) | MTP head, 2 drafts, before | after | DFlash2, 7 drafts, before | after |
|---|--:|--:|--:|--:|
| drafting graph (fold, drafting, restore), span | 1,041 | 637 | 944 | 738 |
| the head over its rows | 599 (two passes) | 208 | 315 (one pass, 7 columns) | 108 |
| its argmax / top-16 | 8 | 12 | 36 | 35 |
| the drafter's own layers | 356 | 355 | 471 | 470 |
| fold and restore | 63 | 62 | 63 | 66 |

Before, the head and its pick were 58% of the MTP head's drafting graph and 37% of DFlash2's: about 0.28 ms of a
2.69 ms MTP token (#811's served token) and 0.12 ms of a DFlash2 token. After, an MTP round's drafting graph is 404 us
shorter and a DFlash2 round's 206 us; on these six requests the servers committed 2.13 and 2.10 tokens a round with
the MTP head, 2.77 and 2.76 with DFlash2, the MTP head's loss all on the Japanese request (1.98 to 1.83). The verify
round's extra columns cost more than the head: a 3-column MTP pass spans 30% more than a plain round and an 8-column
DFlash2 pass 74% more. The captures after ran with no build beside them; another session's cargo build ran beside
both captures before, which agree within 1 us a stage, and the whole head's kernel in the verify pass reads the same
299 and 325 us in the captures before and after.

**Another open-source engine.** Read in its source (its Qwen4 path; hidden 2,048 and a Q8_0 head; its 2-bit
screens of the head are gated on the hidden width and, inferred from the gates, built for 2,560, so they do not run for
this model): both drafters score a draft vocabulary, a list of
40,282 base ids (a frequency subset of another model's carried by token string) plus context rows; the MTP head's rows
are gathered into a compact copy and scored exactly, DFlash2's read in place through an id map, each logit the whole
head's. The MTP head reads a second tier of 65,774 ids for 32 rounds after a token only that tier holds. Its context
rows are shared by every conversation (DFlash2: a 1,024-row ring, never reset; MTP: 512 rows its request start
clears, any slot's request by its call sites, inferred). It also aligns the MTP head after a verify round with a key/value catch-up over the window and the layer and
head on the last accepted row only, where ours runs the head's layer and head over every column.

**Tokens a round with each list** (`crates/core/tests/flash_next_speculative_gpu.rs`
`on_the_draft_vocabulary_both_drafters_keep_the_text`, hq-e8-2b, one lane, 256 tokens a request; "written": six
requests written for the test, so no token of theirs is the list's by construction; "G1": the converter's G1
prompts and four reference windows; in brackets, written tokens outside the list, of 1,536):

| list | rows | MTP, written | MTP, G1 | DFlash2, written | DFlash2, G1 |
|---|--:|--:|--:|--:|--:|
| the whole head | 248,320 | 2.157 | 2.181 | 2.808 | 2.698 |
| the conversion corpus's ids and the added tokens | 37,969 | 2.029 (140) | 2.086 | 2.573 (146) | 2.473 |
| the same and the load's context rows and whole-head mode | 37,969 + 1,024 | 2.084 | 2.183 | 2.695 | 2.646 |
| the corpus and the tokenizer's ids below 32,768 | 55,342 | 2.073 (91) | 2.156 | 2.704 (99) | 2.716 |
| **the corpus and the tokenizer's ids below 65,536 (shipped)** | **81,878** | **2.104 (62)** | **2.167** | **2.860 (53)** | **2.660** |
| the same and the load's context rows and whole-head mode | 81,878 + 1,024 | 2.127 | 2.214 | 2.829 | 2.681 |
| the corpus and the tokenizer's ids below 100,000 | 110,757 | 2.139 (34) | 2.160 | 2.926 (30) | 2.674 |

On the corpus's ids alone about a tenth of the written tokens fell outside the list, more than its coverage of the
corpus's held-out text (98-99% on chat and code) promised, and the drafters committed 6% and 8% fewer tokens a round:
a missed token ends a DFlash2 path at that draft. A byte-level BPE numbers its tokens in the order it learned their
merges, the most frequent first (Qwen4-35B-A3B's `tokenizer.json`: merge i makes id 256 + i), so the tokenizer's
first ids are a frequency list the artifact already holds:
with them the drafts are within the runs' spread of the whole head's. Japanese is drafted least: its tokens sit in
the tokenizer's extended range (35-45 of 256 written tokens outside every list up to 100,000). The context rows win
back about half of what the narrow list lost, and move the shipped list by 1-2% either way.

**The text.** On the list both drafters keep the text by ADR 0056's rules: their drafts against a draft-free run,
the same text in BF16 KV and within the near-tie rule under hq-e8-2b, and spec-on against spec-off within it, at one
lane, three lanes and a Japanese request. In BF16 KV at three lanes the state a probe reads after the drafts parts
from the draft-free run's, on the whole head exactly as on the list (MTP lane 0, 245,036 of 248,320 logits; DFlash2
lanes 0 and 2): the round's, not the list's, and inferred to predate #829, whose path without a list is unchanged
(identical device code), though it was not run on 554f9a5f itself. The existing tests run three lanes only with the MTP head at three
drafts, where it holds. A conversation moved to KV-RAM or KV-disk and back still drafts as it does alone through the
server, whose loads take the list (`live_moves_gpu`'s Qwen4-35B-A3B legs).

**The op.** `ignis_kernel_flash_next_draft_vocab_test` on the card: each listed row's logit is the whole head's at
that id bit for bit at Qwen4-35B-A3B's and Flash-Next's hidden widths from one row to eight, the top-1 and top-16 are
the whole head's where the list holds them, ties go to the smaller id, and a replayed graph gives what the eager
calls give. The device code of every other kernel the change touched is byte-identical to before (`cuobjdump -ptx`).

## Conclusions

- The head was the largest stage of the MTP head's drafting and a third of DFlash2's; scored on a list of a third of
  its rows it costs 208 and 108 us a round, about 0.1 ms of an MTP token where it was 0.28.
- A list of a conversion corpus's tokens alone is too narrow for what the model writes in chat: the drafts lost more
  than the bytes saved. The tokenizer's own merge order is the frequency list to start from.
- Context rows shared by a load help, but make a draft depend on the other conversations (ADR 0110): per
  conversation they need a state section of the pool or rows the server stages a round.
- The verify round's extra columns, not the head, are what make a DFlash2 round cost about twice a plain one here.

## Not verified

- Served speed: the served pair is 829v-0-554f9a5f and 829v-3-df52caec; #811's command on a quiet card decides.
- The three-lane BF16 state fault's cause.
- Flash-Next's real artifact (it has no list; its path runs as before, byte-identical device code).

## Raw material

`.scratch/829/` in the worktree that ran them: `design.md`, `stages.py`, `nsys-before2/` and `nsys-after2/` (trace
CSVs only; the captures, which embed the environment, deleted), `gpu-vocab3.log`, `gpu-vocab-d.log`.
