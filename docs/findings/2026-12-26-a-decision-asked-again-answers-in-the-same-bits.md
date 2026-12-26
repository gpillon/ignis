# A decision asked again answers in the same bits on the 27B and both Qwen4-35B-A3B files, its prompt's last chunk held to 64 rows; on the 27B a prompt over 480 tokens still moves with where it is cut

- Kind: experiment
- Status: current
- Observed: 2026-12-26
- Last verified: 2026-12-26
- Scope: core / where a question's prompt is cut (`crates/core/src/question_cuts.rs`) and the width the gated delta
  net's prompt kernels start at (`ignis_gdn_prefill_min_tokens`); kernel / the 27B's prompt attention on hq-e8-2b
  (`kernel/src/hq_prompt_attention.cu`); the RTX 5090 at 450 W
- Topic: decide-options
- Related: [GitHub #1032](https://github.com/gpillon/ignis/issues/1032), [GitHub #891](https://github.com/gpillon/ignis/issues/891),
  [a prompt cut under 64 rows from its end reads otherwise](2026-12-25-a-qwen4-35b-a3b-prompt-cut-under-64-rows-from-its-end-reads-otherwise.md),
  [the prompt rows read as decode rows on hq-e8-2b](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md),
  [what each model's confidence is worth](2026-12-22-what-each-models-confidence-is-worth-on-v1-decide.md),
  [the served `locate` on fresh questions](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md)
- Superseded by: none
- Summary: RTX 5090: with a question's last chunk held to 64 rows, a decision asked again moves no bit on both Qwen4 files, nor on the 27B up to 480 tokens; a picture is kept to its last 64 to 127 tokens, a noul over one 3 to 4 times faster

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
| Qwen4-35B-A3B, NVFP4 | 150 | 0 | 0 of 253 (an earlier form of the test) |
| Qwen4-35B-A3B, trellis | 150 | 0 | 0 of 149 |
| 27B, NVFP4 | 150 | 2, one `scalar` over the large picture, asked twice | 0 of 129 of 480 prompt tokens or fewer, 0 of 14 over a large picture, 6 of the 6 others |

The requests are the twin set, a `choice` over arrays of 3, 8, 20 and 60 records, six questions of six lengths in one
request, every kind over a picture of 4,000 tokens, alone and four together, twice a pass, and a `locate` over the 60
(not asked without slots, which refuse it). An earlier form of the test, 254 requests a pass and three passes on the
27B and the NVFP4 file, moved none between passes either.

**Over a picture**, the text after it is most often under 64 tokens, so a question's one kept state is inside the
picture: at the last page with 64 of its tokens left, where a question read whole is cut too. In each pass the first
of a pair of readings is whole and the second resumes there, and they are the same bits on all three files. An earlier
form cut there only to keep or resume, and the 27B then read otherwise with and without it: a `noul` of 4,093 tokens
0.996 with the slots and 0.910 without. The build before read that `noul` at 0.910 with both, and a `scalar` over the
picture as 0.15 with them and 0.25 without.

The 27B's `scalar` moved between passes, not within one: its instructions fill a page before the picture, which other
`scalar`s leave kept, and the first pass read it from token 64, the second from 0. Its first digit's share went from
0.59 to 0.89; the answer stayed 0.15.

**Time over one picture of 4,000 tokens** (another than the test's), its encoding at hand, each question asked four
times through HTTP, at 450 W: the release build of `main` at `83d0e3656`, then a test-profile one of this change
(optimised, its assertions on), over the asks after the whole ones:

| Question | NVFP4 | Trellis | 27B |
|---|---:|---:|---:|
| `noul` | 217 to 240 ms, now 63 to 86 | 237 to 261, now 56 to 95 | 355 to 378, now 76 to 98 |
| `choice` | 219 to 250, now 63 to 82 | 239 to 281, now 60 to 76 | 344 to 368, now 87 to 94 |
| `number` | 80 to 91, now 94 to 100 | 81 to 93, now 85 to 89 | 120 to 131, now 134 to 143 |
| `scalar` | 112 to 124, now 147 to 165 | 127 to 148, now 142 to 148 | 172 to 197, now 195 to 223 |
| four `noul` in a request | 897 to 905, now 243 to 247 | 938 to 960, now 225 to 246 | 1,454 to 1,467, now 321 to 358 |

On `main` a `noul` or a `choice` read the whole picture every time, and so did each question of a request; a `number`
resumed at its opener. The first ask is a whole read on both (619 against 631 ms, 682 against 632, 777 against 825,
encoding included). A readout resumes from its third ask, since a fork is kept by the second request that repeats it.
Where the encoder's pool has given the picture up to another, resuming encodes it again, about 0.35 s more.

**What else moved on the 27B with the slots off**: the three questions over 60 records and the six together (their
prompts' tokens counted as one); every request of 480 prompt tokens or fewer agreed. A sure answer moved by 0.001 to 0.003; a doubtful one
read 0.516 with the slots and 0.617 without.

**Two loads at two contexts.** The 27B without a named context fitted 786,432 tokens on one start and 851,968 on the
next; its rope factor follows (3 and 3.25), and all 133 answers were in other bits. Qwen4-35B-A3B scales no rope.

**The width switches of the prompt kernels**, by reading, and what the runs above say of them:

| Where | Switches at | Moves a bit of a question's answer? |
|---|---|---|
| GDN state, `gdn_prefill::kMinTokens` (`gdn_layer.cu`, `flash_next/gdn.cu`) | 64 rows | yes, on every model: the one held |
| The 27B's W4A4 products (`nvfp4_w4a4.cu` and its siblings) | 64, 96, 128, 192, 384, 512 rows; whole 256-token tiles from 1,024 | no: 249 prompts of up to 480 tokens, cut and whole, agree. Not told apart from the next row over 480 |
| The 27B's prompt attention, its key splits (`pick_splits`) and its window of exact keys | 481 keys; 512 keys before the chunk | yes, past 480 tokens |
| BF16-activation products (`nvfp4_a16_mma.cu`) | 64 rows, 128 for the narrow ones, 26 on compute capability 8.x | no: the drafter's, and weights no answer is read from |
| Flash-Next's sparse attention, its list's splits | 9 to 127 rows | yes, on Flash-Next alone: Qwen4-35B-A3B takes one split (GitHub #891) |

## Finding

Observed:

1. **A question asked again repeats to the bit** on both Qwen4-35B-A3B files, whatever its kind, over text and images,
   alone or in a fan-out, and on the 27B but for one `scalar` over a large picture.
2. **On Qwen4-35B-A3B it is a function of its prompt alone**: read over kept state and read whole it is the same.
3. **On the 27B it is one up to 480 tokens.** Past them a chunk reads the keys it computed itself exactly and those
   more than 512 before it from the KV codec, so a row's keys depend on the chunk it falls in, as Qwen4-35B-A3B's did
   before GitHub #891.
4. **A state kept inside a picture gives the whole read's bits on the three files** once the whole read is cut there
   too, and spares every later question all of the picture but its last 64 to 127 tokens.

Inferred: on the 27B a long question asked again repeats while the server resumes it from the state it left, and may
move once that state is gone and another request's, or none, is read over. On Flash-Next, by reading, both that window
and the splits stay, so a question there repeats only from the same point.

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

- By reading: on Flash-Next a short question over a picture that fitted one chunk now takes two, and so streams its
  experts twice. Its time is not measured.
- Not measured: Flash-Next, a card other than the RTX 5090, a question asked while others decode (the cuts are held on
  the CPU, `crates/core/tests/core_cpu/question_cuts.rs`; the 27B's chunks are narrower then, which moves a prompt over
  480 tokens), and time but over a picture.
- Which of the 27B's readings of a large picture is the better one was not measured. The one served now is what a
  `number` read before when asked again: its last tokens read most of the picture from the KV codec.
- An image of under 64 tokens, which a load serves only with `vision.max_tokens` under 64, can leave a chunk that
  narrow between two images. It is the same chunk whatever is kept, so the answer repeats all the same.
- The 2 folded answers of 24 that differed with the slots on and off (2026-12-25) were not looked for again.

## Follow-ups

**The comparison of two builds, registered 2026-12-26 and not run**: `main` at `83d0e3656` ("today") and the build that
lands ("new"), by `tools/decide-repeats/decide_repeats.py`, on the RTX 5090 at 450 W and a context of 262,144.

- **What had been read before it was registered.** On this change's build, a smoke of the tool asked the NVFP4 file the
  whole twin set twice and the temperature's grid: 0 of 120 answers moved, 30 of the 30 text twins that hold the
  answer were right in both passes, and 2.5 had the log loss of the best fit, 2.48 (0.442). The served test above read
  whether the twins move on all three files, and the table above the times of both builds over another large picture.
  So the bars on moved answers and on right twins repeat a thing seen, on the NVFP4 file wholly, and a large picture's
  times are expected. Nothing else had been read of today's build, nor the logs or the records: the logs are four new
  ones of 3,000 lines (seed 20261260), since the three first chosen had been read by GitHub #1029 and by the
  diagnosis, and each file's records are of a set it was not asked before.
- **Asked**: four pairs of starts a file, the builds alternating (today new, new today, ...), each start asked twice
  over the twin set under `hidden`, 18 `choice` questions over arrays of 3 to 20 records, 14 requests of short
  questions over a picture of 4,000 tokens (every kind alone, and four `noul` together), one folded log's eight
  `locate` questions, six short states of records and, on Qwen4-35B-A3B, two questions of the log read whole. Every
  pair has its own picture, log and records. The new build's first start is then asked the authored decisions, the
  entailment set and the twins for the temperature.
- **Bars on answers**, on each file: the new build answers every question; 0 of its answers in other bits between the
  passes of a start, on the 27B of those promised above: a prompt of at most 480 tokens, and any over the large picture
  but a `number` or a `scalar`, whose instructions can fill a page before the picture (the others that move are
  listed); in its worst pass, no fewer of the text twins that hold the answer
  right than in today's median pass. An error is the build's that gave it, and is never a right answer.
- **The bar on time**, for each kind on each medium (text, picture, large picture): a pair's figure is the median, over
  the questions, of a question's new time over today's, its two asks together; the bar is on the pairs' geometric mean
  with a one-sided 95% bound of Student's t. Held if the upper bound is at most 1.05, missed if the lower one is over
  it, open otherwise. Two starts of one build differed by 5% on the twins' median, 8% on the records' and 13% on a
  folded log's (its worst 16%). At the first spread four pairs hold a kind that is 1% faster and miss one 12% slower;
  at the last, one 10% faster and one 23% slower. With the extension equal times hold at the first two, and the
  folded log's must be 4% faster.
- **One extension**, run if and only if a time reads open and nothing is missed on that file: four more pairs of the
  same questions, judged with the first four. A time still open after it is reported as its interval, and is not held:
  this set cannot tell 5% there.
- **Beside the bars, read and not judged**: how the proposed temperature fits; how many `locate` questions each build
  answers right; how many of the ten questions of each large picture whose answer the drawing decides (what is there,
  how many, which colour most) each build has right, the one reading here of whether the 27B's new readings of a large
  picture are better or worse; and each of the two asks' time apart, since a slower repeat can hide behind a faster
  first ask.
- **Which builds**: each start keeps its program's sha256, and two programs under one name are an error. Amended before
  the run, after a second review: this point, the `number` above and the last two readings.
- **What it cannot tell apart.** The new build also carries GitHub #1031, which keeps the ids of a folded log whole and
  so makes its text longer. The answers that move are this change's alone, since each build is compared with itself. A
  folded log's time and its right answers are both changes' together, so the judge prints both builds' prompt tokens;
  a miss there is laid to neither before a build of this change alone is asked the same. No other kind is folded.
- **A run cut short, a file of it gone, a question absent or a kind with nothing timed** is an error by name, and no
  bar is read. The three files are to take at most 45 minutes of card, the extension apart.
- **After it, if it holds**: one run of the served `locate` floors on each Qwen4-35B-A3B file
  (`crates/server/tests/qwen4_locate_gpu.rs`, about 55 minutes for both), which this comparison does not replace.

Open beside it: whether the 27B's prompt rows should read each key as the decode row at their position does, as
Qwen4-35B-A3B's do since GitHub #891, which cost its prompt route 1.092 times the KLD and its attention 9.5% at 2,048
tokens.
