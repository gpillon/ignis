# Qwen4-35B-A3B's `locate` with a `found` rule measured on it: the heads' shortlist and the labelled `choice` alone on fresh sets

- Kind: experiment
- Status: current
- Observed: 2026-12-23
- Last verified: 2026-12-23
- Scope: `/v1/decide` `locate` on Qwen4-35B-A3B, its served trellis and NVFP4 files and their two uncensored
    files, RTX 5090: a `found` rule, prose's last step and the records' narrowing chosen on the sets the earlier
    studies read, then the heads' shortlist and the labelled `choice` alone judged on fresh sets against the
    27B's floors read as proportions; the bars registered here before the first run
- Topic: decide-locate
- Related: [GitHub #1019](https://github.com/gpillon/ignis/issues/1019) (spec
    [#1017](https://github.com/gpillon/ignis/issues/1017)); the heads study,
    [GitHub #992's finding](2026-12-22-qwen4-35b-a3b-locate-by-its-attention-heads.md); the labelled `choice`
    alone, [GitHub #1009's finding](2026-12-22-qwen4-35b-a3b-locate-by-labelled-choice.md);
    [ADR 0042](../adr/0042-locate-copies-over-a-folded-state.md); the rules,
    [`tools/locate-sets/found_rules.py`](../../tools/locate-sets/found_rules.py); the procedure,
    [`tools/locate-sets/locate_found.py`](../../tools/locate-sets/locate_found.py)
- Superseded by: none
- Summary: Registered before the first run; the verdicts follow below.

## Question

Two studies found that Qwen4-35B-A3B's heads narrow a long text well (a
gold sentence among their first 16 on every prose question to 190K keys)
and that a labelled `choice` names the right segment (every log and record
question, 86% of prose, up to 16 segments). What failed is `found`: the
27B's "none" option rejects right picks on paraphrased record questions and
on prose. And on prose the shortlist's last `choice` names a sentence of the
right paragraph more often than the gold sentence. Chosen on the sets those
studies read, does a `found` rule measured on this model, a last step that
names the sentence inside the picked paragraph and a records narrowing make
either arm -- the heads' **shortlist**, or the labelled **`choice` alone**
over every segment -- hold the 27B's floors on fresh sets as large as the
ones the 27B's `locate` was admitted on, kind by kind, on each served file?

### What is registered (committed before the first run, never moved after)

Everything below is code in `tools/locate-sets/found_rules.py` (the rules,
held by `test_found_rules.py` on synthetic inputs) and `locate_found.py`
(the sets, the routes and the requests). Nothing in it is changed after the
first run that could be judged by it.

**The heads** stay the ones GitHub #992 chose on Q4cal, per file, from its
`read` capture (the keys the attention read, what a served readout
computes): `.scratch/992/results/<file>/choice-read.json`.

**The calibration material** is what the two earlier studies read, and is
never read for a verdict here: #992's Q4cal, Q4fresh, Q4P, Q4J and Q4L (their
extracted features), and #1009's F, R3, P3, P3abs and J3. New requests are
run on them only where none was asked before: every request below on the
served files, and three sets of new questions over their states, made by
`locate_found.py sets --which calibration`:
**Q4Px** (each Q4P window's deleted twin, every hosted question's gold
paragraphs removed and each asked over it, and two questions per window from
the other window of its tier, none of whose gold titles it holds), and
**Q4auth** (21 present log questions of Q4cal and of Q4fresh asked again
over their log as an event it does not hold: written to have no answer).

**The routes.** A question is answered on one of these, each judged on its
own:

| Route | What it reads | Kinds |
|---|---|---|
| `shortlist/read` | the heads' first 16 over the whole text (end heads for logs and records, sum heads for prose), then the last request | logs, records, prose |
| `shortlist/fold` | the log folded (`compress.fold`, the endpoint's fold): past five templates the end heads keep five, a labelled `choice` picks one, past 16 rows of its level 2 the end heads keep 16, the last request over those rows' first lines | logs |
| `choice/read` | a window of `n` segments of the text, every one labelled: the ladder below | logs, records, prose |
| `choice/fold` | the log folded, every template labelled, then every row of the picked one | logs |

**The last request** is asked as a caller asks it: the candidates labelled as
the endpoint labels them (prose inside its paragraphs, every other kind one
line each) as the `state`, and the instruction as written; each `choice` and
yes/no with `undetermined: off` except where `hidden` is named, at the
decision temperature 1.

**The records' narrowing**, two candidates: the end reading (the control),
and the end reading and the sum reading, each standardized over the
candidates, summed (`found_rules.end_plus_sum`). The one with the most
targets among the first 16 on the calibration records (Q4cal, Q4fresh, Q4J)
goes to the verdict; a tie to the control. Logs keep the end reading, prose
the sum reading.

**Prose's last step**, three candidates on `shortlist/read`: `plain`, the
current `choice` over the 16 candidates inside their paragraphs (the
control); `paragraph-choice`, a `choice` of the paragraph among the
candidates' paragraphs, each shown whole and labelled at its title, then a
`choice` of the sentence inside the picked one, each of its sentences
labelled; `paragraph-heads`, the paragraph from that first `choice` and the
sentence inside it with the highest sum reading. On the two paragraph
steps the pointers are the paragraphs the first `choice` gives 0.05 or more,
the picked one naming its picked sentence and each other one its heads'
first shortlisted sentence. The one with the most gold sentences picked on
the calibration prose (Q4cal, Q4fresh, Q4P) goes to the verdict, a tie to
the higher mean paragraph F1 of the pointers. The labelled `choice` alone
keeps `plain`.

**`found`'s candidates**, each a number, higher meaning found
(`found_rules.found_of`):

| Candidate | `found` | Prefills of the last request |
|---|---|---|
| `none` (the control) | the 27B's: `1 - p_none` of the `choice` asked again with the "none" option (`No line of the evidence answers the criterion`, prose `No sentence ...`), and for a log averaged with the yes/no `Is there a line in the evidence that answers this question: <instruction>` | 2, a log 3 |
| `undetermined` | `1 -` the undetermined option's share in the `choice` asked under `hidden` (its default wording), the pick read from that same request | 1 |
| `picked` | the yes/no `Does the <line\|sentence> labelled <L> answer this question: <instruction>` on the plain `choice`'s pick, over the same labelled text | 2 |
| `pick` | the pick's own probability in the plain `choice` (on `paragraph-choice` the paragraph's times the sentence's, on `paragraph-heads` the paragraph's) | 1 |
| `heads` | the pick's reading standardized over the 16 shortlisted candidates (`shortlist/read` only) | 1 |

On prose's paragraph steps `none` and `undetermined` are read over the 16
candidates inside their paragraphs, `picked` over the picked paragraph's
sentences; each step adds its own prefills.

**The cut** of a candidate on a route, kind and file is the smallest one at
which each kind of absent calibration question is flagged (`found` under the
cut) at the 27B's rate (`found_rules.choose_cut`): logs with the target
removed 60%, written absent 65%; prose with the gold paragraphs removed 50%,
from another window 90%; records 90%. It sits halfway between the value it
must exceed and the next value above it. The short sets' absent questions
(a log line replaced by traffic, a record by a filler, the gold sentences
dropped) count with the removed, deleted and absent kinds.

**The choice of a candidate** (`found_rules.choose_found`), for each route,
kind and file: the one whose cut leaves the most right calibration questions
(the pick names a target and `found` is at or above the cut), a tie to the
fewer prefills, then the earlier in the table. One candidate per route, kind
and file is judged on the fresh sets, and no other. The `shortlist/read` and
`shortlist/fold` calibration questions are the routes' own on the calibration
sets above (the fold's on Q4cal's, Q4fresh's, Q4L's and Q4auth's logs); the
`choice/read` ones are windows of 8, 16 and 32 segments of F, R3, P3 with
P3abs and J3, pooled; `choice/fold` reads the fold's logs.

**The fallback**: for a kind on which the shortlist misses with its chosen
`found`, the shortlist's picks are judged alone, with right meaning the pick
names the target, at the same floors for right picks, short states and
prose's pointers. Where they pass, that kind is served with no `found`.

**The fresh sets**, made by `locate_found.py sets` (`tools/locate-sets/`),
none read by any study before, seeds no study used:

| Set | Maker and seed | Questions | Manifest sha256 |
|---|---|---|---|
| Q5short | `generate.py --seed 20261227`, excluding A-D, F, Q4cal, Q4fresh | 240, 201 present: logs 67, records 67, prose 67 | `a8710534b6efa0d5ac645b66bdc5a09aa5bdf24a43e9f253914fe5c6b4d1be7f` |
| Q5P | `prose_windows`, seed 20261228, `prosehay.py`'s windows: tiers 16K, 64K, 128K and 190K tokens (the 27B's tokenizer), 5 windows each, 6 questions a window, excluding A-F, P, P2, P3, Q4cal, Q4fresh, Q4P, Q5short | 260: 120 present (30 a tier), 120 with their gold paragraphs removed (each window's twin without the gold paragraphs of all it hosts), 20 asked of another window of the tier | `f1f15bec3a97f6bca40e7f73dbb218814953d9e9b5a1f2f99e189a84eb641df5` |
| Q5J | `zd_records.py build --seed 20261229 --lengths 1000 3300 --targets 8 --absent 2` | 120: 96 present, 24 absent, in 6 arrays | `adafc6d00cd4bf0548314979af3464154d530c56e674a315fe7bbe81cf1ae764` |
| Q5L | `log_hosts`, seed 20261230, `logs.py`'s events and traffic: 11 logs of 3,000 lines, 11 of 10,500 and 4 of 30,000 (the fold only), 6 asked events a log | 364: 156 present, 156 with the target removed (the log's twin, each asked event's line an ERROR line of an event nobody asks of it, so a question sees as many ERROR lines as its present twin), 52 written absent (an event the log does not hold) | `dfee49b82381aaa90d5efaa30b6b2712ad778d189121089ada33e1125fe12fdb` |

They are at least the bars' own sets: short states 240 with 201 present;
prose 120 present from 16K to 190K keys, 120 gold-removed, 20 from another
window (against 108, 72, 12); records 96 present and 24 absent over arrays
of 1,000 and 3,300 (against 90 and 18); logs over 3,000 and 10,500 lines
132 present, 132 removed and 44 written absent (against 120, 120, 42), and
24, 24 and 8 more at 30,000 lines for the fold. The 27B's real-log set
cannot be remade from a seed: it is calibration material (R3), and the logs
are judged on synthetic ones.

**The floors**, the 27B's as proportions (`found_rules`), each judged on at
least 10 questions and reported with the number of questions it held by:

| Floor | Set | Rate |
|---|---|---|
| right (the pick names a target, `found` at or above its cut) | the long set's present questions | logs 85%, prose 85%, records 90% |
| short states right | Q5short's present questions of the kind | logs 39/43, records 44/46, prose 56/67 |
| `found` kept | the long set's present questions whose pick names a target | 95% |
| absent flagged (`found` under the cut) | the long set's absent questions | logs removed 60%, written 65%; prose gold-removed 50%, other window 90%; records 90% |
| prose: the served pointers' mean paragraph F1 (no pointer below the cut) | Q5P present | 0.75 |
| prose: a gold sentence among the heads' first 16 | Q5P present, the shortlist | 95% |
| the shortlist right at least as often as the labelled `choice` alone over every segment | Q5short present, at most 256 segments | -- |

**The rule.** A route of an arm passes for a kind on a file when every floor
holds. The shortlist's served length is the longest target its fresh set
covered. The labelled `choice` alone climbs windows of 4, 8, 16, 32, 64, 128
and 256 segments, from the smallest up, cut from every fresh set (logs and
records `choice_ladder.cut`'s windows around the target, a removed line's at
its twin's position; prose `found_rules.paragraph_window`'s, its gold
paragraphs whole and then other paragraphs of the state whole, in a seeded
order, while they fit), each rung judged on its own windows; the first rung
that misses ends the kind's climb, and its supported number of segments is
the largest rung at which it and every smaller one held every floor. Under
16 it misses. `choice/fold` is judged at the fold's own size, its largest
number of templates and rows reported. A log is judged both ways, folded and
read whole.

**The uncensored files** are read, last, with their standard file's heads,
narrowing, last step, `found` candidate and cut, on the same fresh sets, for
every kind, arm and route the standard file passed, against the same floors
(the labelled `choice` alone up to its standard file's supported rung), and
pass or miss.

**The measurement.** The served containers: trellis
`qwen4_35b_a3b.ignis`, NVFP4 `qwen4_35b_a3b_nvfp4.ignis`, and their
uncensored files `qwen4_35b_a3b_abliterated.ignis` and
`qwen4_35b_a3b_abliterated_nvfp4.ignis`. The heads read through the harness
of GitHub #1010 (`qwen4_attention_head_locate_gpu.rs`, hq-e8-2b, chunk
2,048, the copy scaffold and its twin) with the prompts over one state
sharing its prefix (`IGNIS_LOCATE_SHARE_PREFIX=1`: prefilled once, kept as a
prompt checkpoint, each prompt's own tokens after it, as the served
shortlist reads a window's questions and baseline), checked against #992's
whole-prompt dumps before any calibration run; extracted with
`calibrate.py extract`. The requests through a release server built from
this branch, started with `--config` naming an empty file.

## Evidence

- **The shared prefix, checked first** (2026-12-23, trellis file, Q4P-016k's
  12 questions, `read` and `every`): this branch's harness dumping whole
  prompts gives #992's dump bit for bit; over a shared prefix -- kept as a
  prompt checkpoint with or without the next token named, or as a host
  snapshot restored, the three bit for bit the same -- each head's winning
  segment agrees with the whole prompt's on 1,565 of 1,920 head readings and
  the sum heads' first 16 on 2 of 12 questions, while the target's rank in
  the sum reading is the same on 11 of 12 (1 against 2 on the twelfth).
  Inferred: a prompt over a claimed prefix reads the prefix's keys past its
  last 512 through the codec, where a whole prompt reads its last chunk's
  plain; the served shortlist reads a question over the prefix its baseline
  keeps, so the shared prefix is the served reading and every new dump here
  uses it. The calibration's earlier features stay #992's whole prompts.

- **The calibration** (2026-12-23, both files, every request on the served containers; the answers in
  `.scratch/1019/work/<file>/answers-cal.jsonl`). The records' narrowing: **end+sum** on both files (targets in
  the first 16 of 182 calibration records questions: trellis 175 against the end reading's 173, NVFP4 176 against
  171). Prose's last step: **paragraph-choice** on both (gold sentences picked of 182: trellis 158, against 153
  for `plain` and 151 for `paragraph-heads`; NVFP4 160, 158, 151). Each `found` candidate, its cut at the 27B's
  absent rates and what it keeps (right: the pick names a target and `found` is at or above the cut), the chosen
  one in bold; one candidate per route, kind and file goes to the verdict:

  | trellis | candidate: right of present (cut; absent flagged) |
  |---|---|
  | shortlist/read:logs | none 162/164 (0.000982; removed 25/32, authored 28/42); **undetermined 162/164 (0.00299; removed 25/32, authored 28/42)**; picked 162/164 (8.55e-05; removed 21/32, authored 30/42); pick 162/164 (0.996; removed 25/32, authored 28/42); heads 158/164 (3.28; removed 20/32, authored 29/42) |
  | shortlist/read:prose | **none 146/182 (0.000553; deleted 40/74, cross 15/16)**; undetermined 144/182 (0.000263; deleted 47/74, cross 15/16); picked 72/182 (0.899; deleted 65/74, cross 15/16); pick 55/182 (0.999; deleted 62/74, cross 15/16); heads 80/182 (3.18; deleted 62/74, cross 15/16) |
  | shortlist/read:records | none 168/182 (0.000917; absent 35/38); **undetermined 172/182 (0.00303; absent 35/38)**; picked 154/182 (0.0638; absent 35/38); pick 170/182 (0.996; absent 35/38); heads 158/182 (3.08; absent 35/38) |
  | shortlist/fold:logs | none 163/164 (0.154; removed 21/32, authored 28/42); undetermined 162/164 (0.235; removed 24/32, authored 28/42); **picked 163/164 (0.0276; removed 20/32, authored 32/42)**; pick 0/164 (1; removed 32/32, authored 42/42) |
  | choice/fold:logs | none 164/164 (0.291; removed 21/31, authored 28/42); undetermined 163/164 (0.516; removed 20/31, authored 28/42); **picked 164/164 (0.0192; removed 20/31, authored 28/42)**; pick 0/164 (1; removed 31/31, authored 42/42) |
  | choice/read:logs | none 551/561 (0.00203; removed 240/399, authored 101/126); **undetermined 553/561 (0.00247; removed 240/399, authored 103/126)**; picked 542/561 (4.84e-05; removed 242/399, authored 95/126); pick 529/561 (0.992; removed 240/399, authored 114/126) |
  | choice/read:prose | **none 414/490 (0.00359; deleted 199/255, cross 33/36)**; undetermined 392/490 (0.00631; deleted 215/255, cross 33/36); picked 373/490 (0.000668; deleted 212/255, cross 33/36); pick 237/490 (0.998; deleted 219/255, cross 33/36) |
  | choice/read:records | none 425/447 (0.00396; absent 81/90); undetermined 416/447 (0.0902; absent 81/90); picked 426/447 (0.00059; absent 82/90); **pick 427/447 (0.996; absent 81/90)** |

  | nvfp4 | candidate: right of present (cut; absent flagged) |
  |---|---|
  | shortlist/read:logs | none 164/164 (0.00318; removed 22/32, authored 28/42); **undetermined 164/164 (0.0117; removed 23/32, authored 28/42)**; picked 162/164 (2.02e-05; removed 21/32, authored 28/42); pick 164/164 (0.995; removed 20/32, authored 34/42); heads 162/164 (3.11; removed 24/32, authored 28/42) |
  | shortlist/read:prose | **none 157/182 (0.0708; deleted 39/74, cross 15/16)**; undetermined 149/182 (0.311; deleted 53/74, cross 15/16); picked 98/182 (0.107; deleted 58/74, cross 15/16); pick 61/182 (0.997; deleted 69/74, cross 15/16); heads 29/182 (3.68; deleted 69/74, cross 15/16) |
  | shortlist/read:records | none 170/182 (0.0562; absent 35/38); **undetermined 171/182 (0.11; absent 35/38)**; picked 158/182 (0.00317; absent 35/38); pick 168/182 (0.996; absent 35/38); heads 153/182 (3.29; absent 35/38) |
  | shortlist/fold:logs | none 164/164 (0.0152; removed 20/32, authored 28/42); **undetermined 164/164 (0.0154; removed 26/32, authored 28/42)**; picked 164/164 (0.000918; removed 22/32, authored 28/42); pick 0/164 (1; removed 32/32, authored 42/42) |
  | choice/fold:logs | none 163/164 (0.0208; removed 22/30, authored 28/42); **undetermined 163/164 (0.0251; removed 22/30, authored 28/42)**; picked 163/164 (0.00081; removed 18/30, authored 28/42); pick 0/164 (1; removed 30/30, authored 42/42) |
  | choice/read:logs | none 551/561 (0.0992; removed 240/399, authored 108/126); **undetermined 557/561 (0.203; removed 240/399, authored 108/126)**; picked 543/561 (1.08e-05; removed 240/399, authored 98/126); pick 533/561 (0.974; removed 240/399, authored 114/126) |
  | choice/read:prose | none 414/490 (0.174; deleted 221/255, cross 33/36); **undetermined 423/490 (0.353; deleted 210/255, cross 33/36)**; picked 344/490 (0.000668; deleted 225/255, cross 33/36); pick 212/490 (0.996; deleted 218/255, cross 33/36) |
  | choice/read:records | **none 433/447 (0.0572; absent 81/90)**; undetermined 418/447 (0.881; absent 81/90); picked 424/447 (9.61e-05; absent 81/90); pick 427/447 (0.982; absent 81/90) |

## Finding

(To follow the runs.)

## Implications

(To follow the runs.)

## Limits and unknowns

(To follow the runs.)

## Follow-ups

(To follow the runs.)
