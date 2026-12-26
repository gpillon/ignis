# A decision asked again answers in the same bits on the 27B and both Qwen4-35B-A3B files, its prompt's last chunk held to 64 rows; on the 27B a prompt over 480 tokens still moves with where it is cut

- Kind: experiment
- Status: current
- Observed: 2026-12-26
- Last verified: 2026-12-26
- Scope: core / where a question's prompt is cut (`crates/core/src/question_cuts.rs`) and the prompt route's width
  (`ignis_gdn_prompt_route_tokens`); kernel / the 27B's prompt attention on hq-e8-2b
  (`kernel/src/hq_prompt_attention.cu`); the RTX 5090 at 450 W
- Topic: decide-options
- Related: [GitHub #1032](https://github.com/gpillon/ignis/issues/1032), [GitHub #891](https://github.com/gpillon/ignis/issues/891),
  [a prompt cut under 64 rows from its end reads otherwise](2026-12-25-a-qwen4-35b-a3b-prompt-cut-under-64-rows-from-its-end-reads-otherwise.md),
  [the prompt rows read as decode rows on hq-e8-2b](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md),
  [what each model's confidence is worth](2026-12-22-what-each-models-confidence-is-worth-on-v1-decide.md),
  [the served `locate` on fresh questions](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md)
- Superseded by: none
- Summary: RTX 5090: with a question's last chunk held to 64 rows, none of 134 requests moves a bit when asked again on the 27B and both Qwen4 files; read whole Qwen4 moves none, the 27B only prompts over 480 tokens

## Question

A decision's answer moved with what the server had kept, because its prompt's last chunk could fall under the width at
which the prompt kernels take over (the finding of 2026-12-25). With that chunk held to 64 rows wherever the cut comes
from, and no checkpoint at a `number`'s or a `scalar`'s opener, does a decision asked again answer in the same bits on
every served file, and does any other width switch still move one?

## Evidence

**Served, asked again** (`crates/server/tests/decide_repeats_gpu.rs`, `--profile rtx5090`, one question at a time, at
450 W). Requests whose answer, its shares included, is in other bits:

| File | Requests a pass | Second pass, slots on | Slots on against off |
|---|---:|---:|---:|
| Qwen4-35B-A3B, NVFP4 | 134 | 0 | 0 of 253 (an earlier form of the test) |
| Qwen4-35B-A3B, trellis | 134 | 0 | 0 of 133 |
| 27B, NVFP4 | 134 | 0 | 0 of 129 of 480 prompt tokens or fewer, 4 of the 4 longer |

The requests are the twin set, a `choice` over arrays of 3, 8, 20 and 60 records, six questions of six lengths in one
request and a `locate` over the 60 (not asked without slots, which refuse it). An earlier form of the test, 254
requests a pass and three passes on the 27B and the NVFP4 file, moved none between passes either.

**What moved on the 27B with the slots off**: the three questions over 60 records and the two longest of the six
together; every request of 480 prompt tokens or fewer agreed. A sure answer moved by 0.001 to 0.003; a doubtful one
read 0.516 with the slots and 0.617 without.

**Two loads at two contexts.** The 27B without a named context fitted 786,432 tokens on one start and 851,968 on the
next; its rope factor follows (3 and 3.25), and all 133 answers were in other bits. Qwen4-35B-A3B scales no rope.

**The width switches of the prompt route**, by reading, and what the runs above say of them:

| Where | Switches at | Moves a bit of a question's answer? |
|---|---|---|
| GDN state, `gdn_prefill::kMinTokens` (`gdn_layer.cu`, `flash_next/gdn.cu`) | 64 rows | yes, on every model: the one held |
| The 27B's W4A4 products (`nvfp4_w4a4.cu` and its siblings) | 64, 96, 128, 192, 384, 512 rows; whole 256-token tiles from 1,024 | no: 249 prompts of up to 480 tokens, cut and whole, agree. Not told apart from the next row over 480 |
| The 27B's prompt attention, its key splits (`pick_splits`) and its window of exact keys | 481 keys; 512 keys before the chunk | yes, past 480 tokens |
| BF16-activation products (`nvfp4_a16_mma.cu`) | 64 rows, 128 for the narrow ones, 26 on compute capability 8.x | no: the drafter's, and weights no answer is read from |
| Flash-Next's sparse attention, its list's splits | 9 to 127 rows | yes, on Flash-Next alone: Qwen4-35B-A3B takes one split (GitHub #891) |

## Finding

Observed:

1. **A question asked again repeats to the bit** on the 27B and on both Qwen4-35B-A3B files, whatever its kind, over
   text and images, alone or in a fan-out.
2. **On Qwen4-35B-A3B it is a function of its prompt alone**: read over kept state and read whole it is the same.
3. **On the 27B it is one up to 480 tokens.** Past them a chunk reads the keys it computed itself exactly and those
   more than 512 before it from the KV codec, so a row's keys depend on the chunk it falls in, as Qwen4-35B-A3B's did
   before GitHub #891.

Inferred: on the 27B a long question asked again repeats while the server resumes it from the state it left, and may
move once that state is gone and another request's, or none, is read over. On Flash-Next, by reading, both that window and the splits stay, so a question there repeats only from the same point.

## Implications

- The shares served with the retained slots on are now the ones read without them, by 2.3 in log-odds on average from
  those before on Qwen4-35B-A3B and 0.7 on the 27B
  ([the study's figures](2026-12-22-what-each-models-confidence-is-worth-on-v1-decide.md)). The temperatures proposed
  there (2.5 and 0.75) were fitted on the readings before; the default stays 1.
- **A `locate`'s heads read the whole prompt's rows too now.** The floors of Qwen4-35B-A3B's served `locate` and its
  `found` cuts were chosen on the readings before, and on a load without slots its records missed two floors
  ([the check](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md)): they need the check below.
- The check that found the 27B's limit is the one to run on a change of either attention.

## Limits and unknowns

- Not measured: Flash-Next, a card other than the RTX 5090, a question asked while others decode (the cuts are held on
  the CPU, `crates/core/tests/core_cpu/question_cuts.rs`), and time.
- Over several images, an unreasoned question asked beside a reasoned one can resume from a state the reasoning left,
  cut at an image off the 64-token grid.
- The 2 folded answers of 24 that differed with the slots on and off (2026-12-25) were not looked for again.

## Follow-ups

**Registered 2026-12-26, before its first request, and not run**: two builds, `main` at `83d0e3656` ("today") and
GitHub #1032's ("new"), by `tools/decide-repeats/decide_repeats.py`, on the RTX 5090 at 450 W.

- **Asked**, twice a start, three starts a build on each of the three files, the builds alternating (today new, new
  today, today new): the twin set under `hidden` (its `choice` questions with their options as `criteria`, which the
  diagnosis's script got refused), 18 `choice` questions over arrays of 3 to 20 records, and the `locate` questions of
  three folded logs of 3,000 lines. In the first start of each build, once: `locate` over records the file was not
  asked before (280 questions on each Qwen4-35B-A3B file, 160 short states on the 27B) and, on Qwen4-35B-A3B, the
  same three logs read whole. In the new build's first start, the authored decisions, the entailment set and the
  twins under `hidden`, for the temperature.
- **Bars**, on each file: every question answered on both builds; 0 answers in other bits between the new build's
  passes; its text twins whose evidence holds the answer right on no fewer than the median of today's passes; its
  `locate` questions right on no fewer than today's less 3, the margin the served floors are held by; the median, over
  a kind's questions, of the new time over today's at most 1.05 in every pair of starts (over it in every pair is a
  miss, on both sides of it is open); and the log loss at the proposed temperature within 0.02 of the best fit's.
- **After it, if it holds**: one run of the served `locate` floors on each Qwen4-35B-A3B file
  (`crates/server/tests/qwen4_locate_gpu.rs`, about 55 minutes for both), which this measurement does not replace.

Open beside it: whether the 27B's prompt rows should read each key as the decode row at their position does, as
Qwen4-35B-A3B's do since GitHub #891, which cost its prompt route 1.092 times the KLD and its attention 9.5% at 2,048
tokens.
