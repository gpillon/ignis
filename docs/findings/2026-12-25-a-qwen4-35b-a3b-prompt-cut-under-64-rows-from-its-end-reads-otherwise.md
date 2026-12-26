# A Qwen4-35B-A3B prompt whose last chunk is under 64 rows reads otherwise than the same prompt whole: a decision's answer moves with what the host's retained slots hold

- Kind: experiment
- Status: corrected
- Observed: 2026-12-25
- Last verified: 2026-12-25
- Scope: kernel / the gated delta net's prompt route (`kernel/src/gdn_prefill.h`, `kernel/src/flash_next/gdn.cu`) and
  core / where a decision's prompt is cut (`RequestInput::prefill_tail`, the prompt checkpoint in `concrete.rs`), on
  both Qwen4-35B-A3B files; the RTX 5090 at 450 W
- Topic: decide-options
- Related: [GitHub #1032](https://github.com/gpillon/ignis/issues/1032), [GitHub #891](https://github.com/gpillon/ignis/issues/891),
  [the prompt rows read as decode rows on hq-e8-2b](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md),
  [what each model's confidence is worth](2026-12-22-what-each-models-confidence-is-worth-on-v1-decide.md),
  [a request's own questions took each other's kept prompts](2026-12-24-a-requests-own-questions-took-each-others-kept-prompts.md)
- Superseded by: none
- Corrected by: [GitHub #1032](https://github.com/gpillon/ignis/issues/1032),
  [a decision asked again answers in the same bits](2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)
- Summary: RTX 5090, Qwen4-35B-A3B: a last chunk under 64 rows takes the GDN's recurrent kernel and moves the logits by 0.5 to 4.8; retained slots cut decisions there until #1032, none since. Kept state is exact, no run nondeterministic

## Question

On Qwen4-35B-A3B a `/v1/decide` answer can depend on what the server answered before and on the load: one prompt's
share differs read whole or over a kept prompt, a folded log's answers differ between two loads of different contexts,
and repeats of one question differ with the host's retained slots on. Is it nondeterminism, a loss in what is kept, or
arithmetic, and is it one cause?

## Evidence

**One prompt, four reads.** `crates/core/tests/qwen4_resumed_prompt_gpu.rs` reads a prompt of 256 or 1,536 tokens and
a tail of 1 to 127 whole, whole again, cut before the tail, and from a prefix published there and claimed by another
sequence, on hq-e8-2b and FP8 prompt activations:

| Tail | Whole twice | Claimed against cut | Cut against whole |
|---|---|---|---|
| 64, 65, 72, 100, 127 rows | same bits | same bits | same bits |
| 1, 5, 8, 9, 20, 50, 63 rows | same bits | same bits | other bits: the largest logit moves by 0.8 to 4.8 on the NVFP4 file, 0.5 to 3.3 on the trellis one |

Five cuts a server makes of prompts of 2,185 to 7,095 tokens, each leaving 73 rows or more, give the whole read's bits
too. All of it holds on both files.

**By layer**, the last row's attention input, the norm of the difference over the row's own norm (another prompt's row,
the control: 0.66 to 1.62), tails of 20, 50 and 63 rows:

| Layer | NVFP4 | Trellis |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 0.008 to 0.031 | 0.012 to 0.047 |
| 6 | 0.08 to 0.15 | 0.04 to 0.13 |
| 12 | 0.11 to 0.43 | 0.10 to 0.28 |
| the largest of those read | 0.20 to 1.19 | 0.16 to 0.83 |
| the last | 0.13 to 0.43 | 0.12 to 0.26 |

**The component.** With `ignis::gdn_prefill::kMinTokens` at 9 instead of 64 (a build not kept), tails of 9, 20, 50 and
63 rows give the whole read's bits on the NVFP4 file; tails of 1 to 8 still move. The switch
`IGNIS_GDN_PREFILL=vendored` does not help: that route also runs its recurrent kernel under 64 rows.

**Through the server.** The 80 answers of the twin set's text pairs that are not a `choice`, 18 `choice` questions on records and 24 `locate`
questions on three folded 3,000-line logs, asked in one order, again and again, on the NVFP4 file. Answers in other
bits (other picks), by build: as it is; with a decision's last chunk held to 64 rows (`prefill_tail`, its cut on the
page grid); and with the constrained decodes' checkpoint at their opener refused as well (neither build kept):

| Compared | Set | As it is | Tail of 64 | And no checkpoint |
|---|---|---:|---:|---:|
| first pass, second pass | twins | 32 (4) | 26 (5) | 0 |
| | folded logs | 3 | 0 | 0 |
| second pass, third pass | twins | 16 (1) | 2 | 0 |
| two starts, first pass | folded logs | 4 | 0 | not run |
| 1,048,576 and 917,504 of context, first pass | folded logs | 6 | 0 | not run |
| the same, second pass | folded logs | 8 | 0 | not run |
| retained slots on, off | twins | 78 (5) | 28 (5) | 0 |
| | records | 18 | 0 | 0 |
| | folded logs | 24 | 2 | 2 |

With `--reuse-retained-host 0` no answer moved between two passes on any build that ran two. The trellis file as it
is: 32 twins of 80 (3 other picks) and 3 folded answers of 24 between two passes. A second run of the NVFP4 row with a
KV-RAM arena of 2 GiB instead of 512 MiB moved 50 twins, then 6.

**Time a question**, NVFP4, one question at a time through HTTP but the folded logs' 8 a request, first and later
passes, at 450 W (not comparable with timings before 2026-12-25). The spread between runs is wide: with the slots off
the three builds read the same way, and a folded question took 744 to 993 ms on them, a records one 62 to 77:

| Set | Slots on, as it is | Slots on, one route | Slots off |
|---|---:|---:|---:|
| twins | 87 to 95 ms | 72 to 76 ms | 76 to 80 ms |
| records | 137 to 140 ms | 105 to 107 ms | 74 to 77 ms |
| folded logs | 591 to 606 ms | 463 to 471 ms | 970 to 993 ms |

## Finding

Observed:

1. **Nothing is nondeterministic and nothing kept is worse**: a whole read twice gives the same bits, and a claimed
   prefix the bits of the cut that made it.
2. **The arithmetic changes under 64 rows.** A last chunk of 1 to 63 rows runs the gated delta net's recurrent kernel,
   a wider one the prompt's, which sums in other spans; from layer 1 on the state differs. A chunk of 8 rows or fewer
   also takes the matrices' GEMV on BF16 activations.
3. **What the retained slots hold decides the cut.** A decision publishes its prompt at the last page floor that leaves
   one token, so its last chunk is usually under 64 rows; a constrained decode (`number`, `scalar`) also takes a
   checkpoint at its opener, about 5 rows from the end. Neither cut is made when the prefix is held already in another
   form, when no slot is free, or with the slots off.
   *2026-12-26: no longer so. Since GitHub #1032 a decision's last chunk always holds 64 rows or more and a constrained
   decode takes no such checkpoint, whatever the slots hold
   ([what it reads since](2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)).*
4. **It is one cause for the three observations.** Holding every last chunk to 64 rows and refusing that checkpoint
   leaves no answer that moves between passes; the context's size moved nothing once the tail was held.
5. The trellis file has it too, a little smaller; the NVFP4 file is not special.

Inferred: the small difference grows through the layers because activations are quantized and the experts are picked by
score; and a load's context matters only through the pages it leaves for kept prompts, since two starts of the same
context already differ as much.

## Implications

- A decision's answer is a function of its prompt alone if its last chunk always holds 64 rows or more and no cut is
  made nearer the end. No timing here reads that as slower (it saves a narrow chunk and re-reads at most 64 tokens
  more); the 20% it reads faster is within the spread between runs.
- It would move the served answers with the retained slots on to the ones they have with the slots off. The floors of
  the served GPU tests and the per-model temperatures were chosen on the readings of their own flags and would need
  one check.
- Lowering `kMinTokens` alone is not enough: the checkpoint's tail is under 9 rows.

## Limits and unknowns

- 2 folded answers of 24 still differ between the slots on and off on the build with one route, by 0.0017 at most; the
  cause is not found. They do not move between passes or starts.
- The exact share pair of the first observation (0.99997 and 0.9796) was not asked again: its prompt was not recorded.
  No folded answer changed its pick here, only its shares.
- Which reading is the better one was not measured; the whole read is the one every cut of 64 rows or more gives.
- The 27B's layer has the same 64-row rule (`kernel/src/gdn_layer.cu`); its reads were not measured.
- State restored from KV-RAM was not read apart from the state claimed on the device.
- A chat's prompt is cut at its opener too; not measured.

## Follow-ups

- The change of the two cuts, on #1032: made, and read on the served files, the 27B's too
  ([a decision asked again answers in the same bits](2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)).
- The raw runs and the scripts: `.scratch/1031/1032/` of the machine they ran on.
