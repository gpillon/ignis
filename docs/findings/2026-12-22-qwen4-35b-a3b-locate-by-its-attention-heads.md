# Qwen4-35B-A3B's attention heads held to the 27B's `locate` bars

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: `/v1/decide` `locate` on Qwen4-35B-A3B, both files (trellis and NVFP4): the attention-score tap of GitHub
    #1010 at a prefill's last position, the copy scaffold less its content-free twin, hq-e8-2b, chunk 2,048, RTX
    5090; the 27B's vote and shortlist bars on fresh sets; the bars registered here before the first run
- Topic: decide-locate
- Related: [GitHub #992](https://github.com/gpillon/ignis/issues/992) (spec
    [#997](https://github.com/gpillon/ignis/issues/997)); the tap,
    [#1010](https://github.com/gpillon/ignis/issues/1010); [ADR 0041](../adr/0041-the-readout-reads-a-text-span.md),
    [ADR 0042](../adr/0042-locate-copies-over-a-folded-state.md); the 27B's admissions:
    [the vote's go](2026-09-27-locate-by-head-vote-go.md), [through `/v1/decide`](2026-09-27-locate-through-decide.md),
    [the shortlist's acceptance](2026-09-28-locate-shortlist-acceptance-partial.md),
    [the end heads](2026-09-28-zero-decode-locate-exploration.md); this model's labelled `choice` alone,
    [GitHub #1009's finding](2026-12-22-qwen4-35b-a3b-locate-by-labelled-choice.md); the procedure,
    [`tools/locate-sets/calibrate.py`](../../tools/locate-sets/calibrate.py)
- Superseded by: none
- Summary: RTX 5090, both files, both captures: miss. The vote beats this model's labelled choice but misses the 27B's records floor; the shortlist misses short records and prose pointers, its heads keeping a gold sentence in their first 16 to 190K.

## Question

On the 27B a `locate` is answered by calibrated heads: a vote of heads over a
short text (ADR 0041), or heads that narrow a long text to 16 candidates a
labelled `choice` decides (ADR 0042). On Qwen4-35B-A3B a `locate` is refused
today, and GitHub #1009 asks whether its labelled `choice` alone can answer
one. Do its heads find a segment well enough to pass the bars the 27B's
vote and shortlist were admitted on: on fresh sets from the same makers,
against this model's own labelled `choice`, on both files, with both
captures, below and above the 2,051 keys past which its attention reads only
the keys its indexer lists?

### The bars (registered before the first run)

Written and committed (ff28630b6) before any dump of these sets was made;
they do not move after that commit. Each **arm** -- a file (trellis, NVFP4) and a capture
(`read`, `every`) -- is calibrated on its own and judged on its own.

**The captures.** The tap scores every head at the last position (`q . k /
16`, before the softmax) over the state's keys. Up to 2,051 visible keys the
attention reads every key, and `read` and `every` are the same bits. Past
it, the attention reads the keys its indexer lists, 2,048 a layer (the
indexer's 512 blocks of 4) and the query's own incomplete block: `read`
holds the scores of those, `-inf` on the rest, so a softmax over the span
weighs what the attention weighed; `every` scores every key. `read` is what
the program computes anyway; `every` past 2,051 is what it does not -- a
served path reading it would pay one more `q . k` per head at the last
position over every key of the span, decoded from the codec under hq-e8-2b.

**The vote** passes on an arm when, on the fresh short set Q4fresh:

1. **V1** (spec 18's rule 2): on the present questions with at most 256
   segments, its top-1 is within **5 points** of this model's labelled
   `choice` over every segment (`labelled.py` through `/v1/decide`, the same
   file) overall, and within **10 points** on the paraphrase half;
2. **V2** (spec 18's rule 4, the floors phase B's acceptance was judged at):
   on the present questions within its ceiling, each family at or above the
   27B's set-D floor rate -- logs **41/43** (95.3%), records **43/45**
   (95.6%), prose **58/67** (86.6%).

Its **ceiling** (spec 18's rule 3: the longest of the set's three lengths
whose top-1 is within 5 points of the shortest's) is reported, not a bar:
it says up to where a pass would serve.

**The shortlist** passes on an arm when:

1. **S1** (spec 22's rule 2, the heads' part): on Q4fresh's present
   questions with at most 256 segments, the labelled `choice` over the
   heads' first 16 is right **at least as often** as the labelled `choice`
   alone over every segment;
2. **S2** (spec 22's rule 11, short states): on Q4fresh's present
   questions, right per family at least logs **39/43** (90.7%), records
   **44/46** (95.7%), prose **56/67** (83.6%);
3. **S3** (spec 22's rule 4 and spec 23's HP3, prose): on Q4P's present
   questions (16K to 190K tokens), right on at least **85%**, a gold
   sentence among the heads' first 16 on at least **95%**, and the
   paragraph pointers' (the candidates the `choice` gives 0.05 or more)
   mean F1 at least **0.75**;
4. **S4** (spec 22's rule 5, records): on Q4J's present questions (arrays of
   1,000 and 3,300 records), right on at least **90%**;
5. **S5** (spec 22's rule 1, logs): on Q4L's present questions (logs of
   3,000 and 10,500 lines), right on at least **85%**.

**Right** is the pick naming the target -- for prose a gold sentence -- as
the pick alone, without `found`.

**Not judged, and why.** Spec 22's rule 3 (latency: nothing here is a
timing), rules 6-8 (`found`: the last `choice`'s "none" option and its
yes/no, which are the `choice`'s and not the heads'), rule 9 (`auto`) and
rule 10 (the 27B's vote unchanged). Rule 1's set was a real cluster capture
with questions written by hand, which no seed remakes: the logs here are the
synthetic long-log maker's, read without a fold (`compression: none`, the
heads over the whole log, their hardest narrowing); a fold's levels are
short texts, which Q4fresh measures. Arrays of 10,000 records and prose past
200K tokens pass the 27B's window of 200,000 keys, the longest evidence one
of its readings serves, and are out of scope.

**The verdict.** A method passes on a file when it passes on one capture;
each capture's verdict is reported. A miss stops the method here, and the
finding says what in it looked worth another look.

**What is reported beside the bars**: every figure by family, by length and
by side of 2,051 keys (a prompt of at most 2,051 tokens is read densely);
the vote and each reading's top-1 on the long sets; the heads' first-16
recall everywhere; the labelled `choice` on Q4fresh (on the long sets it
cannot be asked: they hold more than 256 segments).

### The procedure

`tools/locate-sets/calibrate.py`, written before the first run (its
docstring states the rules): the copy scaffold and its twin only
(`IGNIS_LOCATE_VARIANTS=s2,s2-na`); the vote's heads ranked by one-head
training hits, K in {1, 3, 5, 8, 16, 32} by 5-fold cross-validated hits; the
end heads ranked by their best one-head hits at a segment's last key, its
separator or the next segment's first key, K in {8, 16, 32} by 5-fold
cross-validated hits of the end reading; prose shortlisted by the vote's
heads' sum reading, logs and records by the end heads' end reading. Every
choice is made on Q4cal alone.

### The sets

| Set | Command (`tools/locate-sets/`) | Role | Manifest sha256 |
|---|---|---|---|
| Q4cal | `generate.py --seed 20261222 --exclude A B C D F` | calibration: every choice | `43f5dd688bf68544065e21dca58c256e3139e9fd2483d21cfa1d1c12a2838804` |
| Q4fresh | `generate.py --seed 20261223 --exclude A B C D F Q4cal` | fresh, short: the vote, S1, S2 | `223acb208daf4cc065331cc35a1dc3bfdcf4fe8744c31bdbc1926ce3b24f2513` |
| Q4P | `prosehay.py --seed 20261224 --tiers 16000 64000 128000 190000 --windows 2 --per-window 6`, excluding A-F, P, P2, P3, Q4cal, Q4fresh | fresh, prose: S3 | `67b1ee1c543678e1966f79d12d30070e06359ae76826ccf1f06135af178add61` |
| Q4J | `zd_records.py build --seed 20261225 --lengths 1000 3300 --targets 4 --absent 1` | fresh, records: S4 | `a4cd6e363365adaba28fa2556938de7c516ad200a0c07677588bb10b858f2d66` |
| Q4L | `long.py generate --seed 20261226 --lengths 3000 10500 --per 18` | fresh, logs: S5 | `c572ad95d36dd74afd6487e79c4f5fce34bd72161403fe2ca1cbf32fbd8f0f5f` |

Q4cal and Q4fresh are 240 questions each (80 per family, 13 absent), logs
of 60, 250 and 1,000 lines and arrays of 20, 80 and 300 records (about 1K,
4K and 18K tokens), prose of about 1.4K. Q4P holds 48 questions in two
windows per tier, Q4J 48 present and 12 absent in three arrays per length,
Q4L 30 present and 6 absent. The window budgets were counted with the 27B's
tokenizer; the keys this model reads are the dumps' own. The sets stay in
`.scratch/` (never committed: HotpotQA's text and the synthetic states).

## Evidence

- **The runs**, 2026-12-22, RTX 5090 shared with other agents' runs, every
  dump under the GPU lock (`make gpu-run`), nothing timed. The files are the
  served containers, `qwen4_35b_a3b.ignis` (trellis) and
  `qwen4_35b_a3b_nvfp4.ignis` (NVFP4), loaded by the harness
  (`IGNIS_LOCATE_ARTIFACT`), hq-e8-2b, chunk 2,048, the copy scaffold and its
  twin (`IGNIS_LOCATE_VARIANTS=s2,s2-na`), the harness as the commit that
  registered the bars has it. Each set was dumped once per file; each dump's two captures were
  extracted and its scores deleted. The labelled `choice` over every segment
  (`labelled.py`) and the shortlist's last `choice` (`calibrate.py ask`) went
  through a release server built from the branch's base (679edcabb: this
  branch changes no server source), on each file, `undetermined`
  at the server's default then, `off`, the decision temperature 1. Raw
  material in the worktree's `.scratch/992/` (logs, choices, ranks, answers,
  judgements); the sets are not committed.
- **The heads chosen on Q4cal** (`calibrate.py choose`; K by 5-fold
  cross-validated hits on its 201 present questions):

  | Arm | Vote (K) | End heads (K) |
  |---|---|---|
  | trellis, `read` | 5: L35.h3 L23.h4 L23.h15 L27.h3 L35.h11 | 8: L23.h2 L31.h10 L23.h15 L23.h7 L23.h5 L23.h4 L19.h4 L27.h1 |
  | trellis, `every` | 8: L23.h4 L35.h3 L23.h15 L27.h3 L35.h11 L19.h4 L35.h14 L23.h14 | 8: L23.h2 L31.h10 L23.h15 L23.h7 L23.h5 L23.h4 L23.h14 L19.h4 |
  | NVFP4, `read` | 5: L23.h15 L35.h3 L27.h3 L23.h4 L35.h11 | 8: L23.h2 L23.h15 L31.h10 L23.h4 L23.h5 L23.h7 L23.h0 L23.h8 |
  | NVFP4, `every` | 5: the same | 8: L23.h2 L23.h15 L31.h10 L23.h4 L23.h7 L23.h5 L23.h0 L23.h8 |

  The same few heads of layers 23, 27, 31 and 35 lead on both files and
  both captures.
- **The vote**, Q4fresh's present questions (a miss in bold):

  | | trellis `read` | trellis `every` | NVFP4 `read` | NVFP4 `every` |
  |---|---|---|---|---|
  | V1: at most 256 segments, vote / labelled `choice` alone | 141 / 129 of 155 | 141 / 129 | 138 / 122 | 138 / 122 |
  | V1: the paraphrase half | 71 / 63 of 80 | 71 / 63 | 67 / 62 | 67 / 62 |
  | by length: short (to 2.3K keys) / 3.4-4.6K / 13-18K | 102/109, 39/46, 37/46 | 101/109, 40/46, 34/46 | 98/109, 40/46, 34/46 | 98/109, 40/46, 33/46 |
  | ceiling (rule 3) | 2,291 keys | 2,291 | 4,643 | 4,643 |
  | V2 within it: logs / records / prose | 20/20, **21/22**, 61/67 | 20/20, **20/22**, 61/67 | **40/44**, **39/44**, 59/67 | **40/44**, **39/44**, 59/67 |
  | **verdict** | **miss** | **miss** | **miss** | **miss** |

  V1 passes everywhere: the vote is 7.7 points ahead of this model's
  labelled `choice` on the trellis file and 10.3 on the NVFP4 one. V2 fails
  everywhere on records, and on the NVFP4 file on logs too; on the trellis
  file by one question (21/22 is 95.5%, the bar 43/45 is 95.6%).
- **The shortlist** (a miss in bold):

  | | trellis `read` | trellis `every` | NVFP4 `read` | NVFP4 `every` |
  |---|---|---|---|---|
  | S1: at most 256 segments, right / labelled `choice` alone | 145 / 129 of 155 | 145 / 129 | 146 / 122 | 146 / 122 |
  | S2: short states, logs / records / prose | 67/67, **63/67**, 58/67 | 67/67, **63/67**, 58/67 | 67/67, **61/67**, 60/67 | 67/67, **61/67**, 60/67 |
  | S3: prose 16K-190K, right / gold in the first 16 / paragraph F1 | **38/48**, 48/48, **0.649** | 42/48, 48/48, **0.661** | 44/48, 48/48, **0.692** | 41/48, 48/48, **0.676** |
  | S4: records 1,000 and 3,300, right (first 16) | **43/48** (44) | **42/48** (44) | 46/48 (47) | 46/48 (47) |
  | S5: logs 3,000 and 10,500 lines, right (first 16) | 30/30 (30) | 30/30 (30) | 30/30 (30) | 30/30 (30) |
  | **verdict** | **miss** | **miss** | **miss** | **miss** |

- **By length**, present questions, the four arms in the order above
  (trellis `read` / `every`, NVFP4 `read` / `every`); the labelled `choice`
  alone where it can be asked (at most 256 segments: on the long sets it
  cannot), trellis / NVFP4. Past 2,051 keys, where the attention reads
  through its indexer's list, are Q4fresh's logs of 250 and 1,000 lines, its
  records of 80 and 300, 5 of its prose questions, and every long question:

  | family, length | n | vote | first 16 | shortlist right | labelled alone |
  |---|---|---|---|---|---|
  | logs, 60 lines (~1K keys) | 20 | 20 / 20 / 20 / 20 | 20 / 20 / 20 / 20 | 20 / 20 / 20 / 20 | 14 / 18 |
  | logs, 250 lines (~4K) | 24 | 22 / 22 / 20 / 20 | 24 / 24 / 24 / 24 | 24 / 24 / 24 / 24 | 22 / 20 |
  | logs, 1,000 lines (~18K) | 23 | 20 / 17 / 17 / 17 | 23 / 23 / 23 / 23 | 23 / 23 / 23 / 23 | -- |
  | logs, 3,000 lines (~53K) | 15 | 11 / 11 / 12 / 11 | 15 / 15 / 15 / 15 | 15 / 15 / 15 / 15 | -- |
  | logs, 10,500 lines (~185K) | 15 | 9 / 11 / 12 / 11 | 15 / 15 / 15 / 15 | 15 / 15 / 15 / 15 | -- |
  | records, 20 (~0.9K) | 22 | 21 / 20 / 19 / 19 | 22 / 22 / 22 / 22 | 22 / 22 / 22 / 22 | 22 / 22 |
  | records, 80 (~3.4K) | 22 | 17 / 18 / 20 / 20 | 22 / 22 / 20 / 20 | 21 / 21 / 20 / 20 | 20 / 15 |
  | records, 300 (~13K) | 23 | 17 / 17 / 17 / 16 | 21 / 21 / 19 / 19 | 20 / 20 / 19 / 19 | -- |
  | records, 1,000 (~42K) | 24 | 20 / 21 / 21 / 21 | 22 / 22 / 23 / 23 | 21 / 21 / 22 / 22 | -- |
  | records, 3,300 (~140K) | 24 | 16 / 21 / 15 / 15 | 22 / 22 / 24 / 24 | 22 / 21 / 24 / 24 | -- |
  | prose, ~1.4K | 67 | 61 / 61 / 59 / 59 | 67 / 67 / 67 / 67 | 58 / 58 / 60 / 60 | 51 / 47 |
  | prose, 16K | 12 | 10 / 10 / 12 / 12 | 12 / 12 / 12 / 12 | 12 / 12 / 12 / 12 | -- |
  | prose, 64K | 12 | 10 / 10 / 8 / 8 | 12 / 12 / 12 / 12 | 7 / 9 / 10 / 9 | -- |
  | prose, 128K | 12 | 7 / 7 / 10 / 10 | 12 / 12 / 12 / 12 | 10 / 11 / 11 / 10 | -- |
  | prose, 190K | 12 | 9 / 10 / 9 / 10 | 12 / 12 / 12 / 12 | 9 / 10 / 11 / 10 | -- |

  The labelled `choice` alone on Q4fresh: trellis 129/155 (logs 36/44,
  records 42/44, prose 51/67), NVFP4 122/155 (38/44, 37/44, 47/67).
- **What each capture sees past 2,051 keys.** The attention reads 2,048
  keys a layer: on the long sets about 4% of a 10,500-line log's lines hold
  a key it read, 5% of a 190K prose window's, 10% of a 3,300-record array's.
  On every one of the 223 present questions past 2,051 keys, on both files,
  a key of the target was on the list of at least 4 of the 10 layers (5 on
  the NVFP4 file), all 10 on 159 and 161 of them. So `read` -- what the
  program computes anyway -- loses nothing measurable against `every`, which
  a served path would pay one more `q . k` pass over the whole span for:
  their figures differ by a question or two either way.
- **Prose's last `choice`** names a sentence of a gold paragraph on 46, 47,
  48 and 47 of 48 questions (the four arms), against 38, 42, 44 and 41 for a
  gold sentence itself; its pointers' paragraph F1 is 0.65-0.69.
- **Exploratory, after the judgement** (chosen with the fresh sets in view,
  so no estimate): on records the end reading drops a target to the bottom
  of the ranking where one end head's lift at the next record's first key is
  large and negative (rank 3,295 of 3,300, twice on the trellis file); the
  sum reading of the vote's heads plus the end reading, each standardized,
  puts the target first on 43-44 of the 48 long records questions and all
  30 long logs on every arm, with no `choice` after it.

## Finding

Observed: by the bars registered before the run, **the vote misses** and
**the shortlist misses**, on both files and with both captures, so nothing
goes on to be served (GitHub #1012 is not started). The vote misses only
the 27B's absolute floors at short lengths, on records on both files (by one
question of 22 on the trellis file) and on logs on the NVFP4 one; against
this model's own labelled `choice` it is ahead, by 7.7 and 10.3 points. The
shortlist misses on short record arrays (61-63 of 67 against 44/46), on
prose's pointer F1 on every arm (0.65-0.69 against 0.75), on prose's pick
with the trellis file's `read` capture (38/48) and on long records with the
trellis file (42-43 of 48 against 90%); it passes on logs to 185K keys
(30/30) and against the labelled `choice` alone (145-146 against 122-129).

What looked promising, observed: **the heads narrow a long evidence.** A
gold sentence is among their first 16 on every prose question from 16K to
190K keys, on both files and both captures, and the target line on every log
question to 10,500 lines; on records 44-47 of 48. The misses come after the
narrowing: the last `choice` picks the right paragraph but not the marked
sentence, and on records a few targets fall out of the first 16. And the
capture the program already computes is enough: past 2,051 keys the
indexer's list holds the target in at least 4 of 10 layers on every present
question, and `read` scores as `every` does.

Inferred: the bars that fail are the 27B's absolute floors, written from the
27B's own check set, and the last `choice`'s, which
[GitHub #1009](2026-12-22-qwen4-35b-a3b-locate-by-labelled-choice.md) found
to be this model's weak step too (read on the `.ninfer` source, not this
served container); the narrowing the study asked about holds.

## Implications

- `locate` stays refused on Qwen4-35B-A3B; no calibration row is recorded
  (`crates/core/src/locate.rs`).
- Worth another look, each on a fresh set with its bar written first:
  prose's last `choice` by paragraph (ADR 0042 names the paragraph pointer
  as a later value: here it is right on 46-48 of 48); the records reading as
  the sum of both standardized readings; and whether the vote's bar on this
  model should be its own labelled `choice`, which it beats, rather than
  the 27B's floors.
- A served method would read the `read` capture: no extra pass past 2,051
  keys, and nothing measured is lost.
- The calibration is a procedure now (`tools/locate-sets/README.md`,
  `calibrate.py`), the end heads' choice included; a new file runs through it
  as these two did.

## Limits and unknowns

- One fresh set per kind, small at length (48 prose, 48 records, 30 logs
  present questions): one question is 2-3 points there, and the trellis
  file's vote misses its records floor by one question.
- Synthetic logs and records, prose from HotpotQA in a haystack of other
  paragraphs; the 27B's logs bar was judged on a real cluster capture, which
  no seed remakes. Logs were read without a fold.
- `found` (the "none" option and the yes/no) was not judged; the labelled
  routes were asked with `undetermined` off, as built before GitHub #1000
  made `hidden` the default.
- The heads were chosen on short texts only (to 18K keys), as the 27B's end
  heads were; nothing was fitted on a long set.
- Nothing past one window of 200,000 keys, and no reasoning before the
  reading.

## Follow-ups

- GitHub #1012 (serving the heads) stays unstarted on this miss; the
  owner decides on the pieces above.
