# Qwen4-35B-A3B's `locate` with a `found` rule measured on it: the heads' shortlist and the labelled `choice` alone on fresh sets

- Kind: experiment
- Status: corrected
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
- Corrected by: [the served `locate` on fresh questions](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md), [the NVFP4 records' second arm](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md), [the logs' higher cuts](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md)
- Summary: RTX 5090, fresh sets: logs pass by the heads' shortlist on both files (10,500 lines whole, 30,000 folded), records by the fallback on trellis; NVFP4 records passed, missed through the endpoint, then held by a second arm; prose misses.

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

- **The fresh runs** (2026-12-23, RTX 5090 shared with the pointing study, every leg under the GPU lock): each
  fresh set dumped once per file over shared prefixes and extracted (`read`), ranked with the calibration's
  heads and narrowing, and asked once through a release server of this branch, each question only the
  requests its chosen rule needs; the labelled `choice` alone climbed from 4 segments kind by kind; the
  uncensored files last, with their standard file's choices, on the routes and kinds their standard file
  passed (the labelled `choice` alone at its rungs). Raw material in the worktree's `.scratch/1019/` (sets,
  features, answers, results, verdicts, logs). Each route, kind and file, every floor as hits over questions
  and (in brackets) the questions it held by, a miss in bold; the served length in the long set's unit
  (lines, tokens of prose, records); the figures by length below each:

  **trellis**

  - `shortlist/read:logs` (`undetermined` cut 0.00299; to 10,500) -> **PASS**: right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 82/132 (+2); authored flagged 29/44 (+0); vs alone 45 vs 34
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 39/66, authored 14/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 43/66, authored 15/22
  - `shortlist/read:prose` (`none` cut 0.000553, paragraph-choice; to 190,000) -> **MISS**: right 101/120 (-1) **miss**; short 57/67 (+1); found kept 101/107 (-1) **miss**; deleted flagged 86/120 (+26); cross flagged 18/20 (+0); F1 0.639 **miss**; gold in 16 120/120 (+6); vs alone 57 vs 50
    - the fallback, no `found` -> **MISS**: right 107/120 (+5); short 60/67 (+4); F1 0.677 **miss**; gold in 16 120/120 (+6); vs alone 60 vs 50
    - by length: 16,000: right 24/30 (picks 26), found kept 24/26, deleted 21/30, cross 4/5, F1 0.6267; 64,000: right 25/30 (picks 25), found kept 25/25, deleted 23/30, cross 4/5, F1 0.6667; 128,000: right 25/30 (picks 28), found kept 25/28, deleted 23/30, cross 5/5, F1 0.6033; 190,000: right 27/30 (picks 28), found kept 27/28, deleted 19/30, cross 5/5, F1 0.6611
  - `shortlist/read:records` (`undetermined` cut 0.00303; to 3,300) -> **MISS**: right 92/96 (+5); short 63/67 (-2) **miss**; found kept 92/94 (+2); absent flagged 19/24 (-3) **miss**; vs alone 41 vs 38
    - the fallback, no `found` -> **PASS**: right 94/96 (+7); short 65/67 (+0); vs alone 43 vs 38
    - by length: 1,000: right 47/48 (picks 47), found kept 47/47, absent 9/12; 3,300: right 45/48 (picks 47), found kept 45/47, absent 10/12
  - `shortlist/fold:logs` (`picked` cut 0.0276; to 30,000, fold up to 29 templates and 4662 rows) -> **PASS**: right 155/156 (+22); short 67/67 (+6); found kept 155/155 (+7); removed flagged 110/156 (+16); authored flagged 42/52 (+8)
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 47/66, authored 18/22; 10,500: right 65/66 (picks 65), found kept 65/65, removed 46/66, authored 18/22; 30,000: right 24/24 (picks 24), found kept 24/24, removed 17/24, authored 6/8
  - `choice/fold:logs` (`picked` cut 0.0192; to 30,000, fold up to 29 templates and 251 rows) -> **MISS**: right 156/156 (+23); short 66/67 (+5); found kept 156/156 (+7); removed flagged 62/156 (-32) **miss**; authored flagged 23/52 (-11) **miss**
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 47/66, authored 15/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 11/66, authored 6/22; 30,000: right 24/24 (picks 24), found kept 24/24, removed 4/24, authored 2/8
  - `choice/read:logs` (labelled `choice` alone, `undetermined` cut 0.00247): supported **16** segments -> **PASS**
    - 4: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 110/132 (+30); authored flagged 41/44 (+12)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 55/66, authored 21/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 55/66, authored 20/22
    - 8: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 94/132 (+14); authored flagged 36/44 (+7)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 50/66, authored 20/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 44/66, authored 16/22
    - 16: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 101/132 (+21); authored flagged 34/44 (+5)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 50/66, authored 19/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 51/66, authored 15/22
    - 32: misses -- right 124/132 (+11); short 62/67 (+1); found kept 124/124 (+6); removed flagged 43/132 (-37) **miss**; authored flagged 19/44 (-10) **miss**
      - by length: 3,000: right 60/66 (picks 60), found kept 60/60, removed 20/66, authored 11/22; 10,500: right 64/66 (picks 64), found kept 64/64, removed 23/66, authored 8/22
  - `choice/read:prose` (labelled `choice` alone, `none` cut 0.00359): supported **None** segments -> **MISS**
    - 4: misses -- right 24/26 (+1); short 12/12 (+1); found kept 24/26 (-1) **miss**; deleted flagged 118/120 (+58); cross flagged 20/20 (+2); F1 0.692 **miss**
      - by length: 16,000: right 10/10 (picks 10), found kept 10/10, deleted 29/30, cross 5/5, F1 0.7333; 64,000: right 4/5 (picks 5), found kept 4/5, deleted 30/30, cross 5/5, F1 0.5333; 128,000: right 3/3 (picks 3), found kept 3/3, deleted 29/30, cross 5/5, F1 0.8889; 190,000: right 7/8 (picks 8), found kept 7/8, deleted 30/30, cross 5/5, F1 0.6667
  - `choice/read:records` (labelled `choice` alone, `pick` cut 0.996): supported **None** segments -> **MISS**
    - 4: misses -- right 89/96 (+2); short 63/67 (-2) **miss**; found kept 89/96 (-3) **miss**; absent flagged 22/24 (+0)
      - by length: 1,000: right 44/48 (picks 48), found kept 44/48, absent 11/12; 3,300: right 45/48 (picks 48), found kept 45/48, absent 11/12

  **nvfp4**

  - `shortlist/read:logs` (`undetermined` cut 0.0117; to 10,500) -> **PASS**: right 131/132 (+18); short 67/67 (+6); found kept 131/131 (+6); removed flagged 80/132 (+0); authored flagged 29/44 (+0); vs alone 45 vs 38
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 44/66, authored 13/22; 10,500: right 65/66 (picks 65), found kept 65/65, removed 36/66, authored 16/22
  - `shortlist/read:prose` (`none` cut 0.0708, paragraph-choice; to 190,000) -> **MISS**: right 104/120 (+2); short 52/67 (-4) **miss**; found kept 104/108 (+1); deleted flagged 67/120 (+7); cross flagged 19/20 (+1); F1 0.659 **miss**; gold in 16 120/120 (+6); vs alone 52 vs 51
    - the fallback, no `found` -> **MISS**: right 108/120 (+6); short 57/67 (+1); F1 0.689 **miss**; gold in 16 120/120 (+6); vs alone 57 vs 51
    - by length: 16,000: right 25/30 (picks 26), found kept 25/26, deleted 13/30, cross 5/5, F1 0.6056; 64,000: right 28/30 (picks 28), found kept 28/28, deleted 20/30, cross 5/5, F1 0.7244; 128,000: right 25/30 (picks 28), found kept 25/28, deleted 18/30, cross 5/5, F1 0.6278; 190,000: right 26/30 (picks 26), found kept 26/26, deleted 16/30, cross 4/5, F1 0.6767
  - `shortlist/read:records` (`undetermined` cut 0.11; to 3,300) -> **PASS**: right 90/96 (+3); short 65/67 (+0); found kept 90/93 (+1); absent flagged 22/24 (+0); vs alone 43 vs 38
    - by length: 1,000: right 46/48 (picks 47), found kept 46/47, absent 12/12; 3,300: right 44/48 (picks 46), found kept 44/46, absent 10/12
  - `shortlist/fold:logs` (`undetermined` cut 0.0154; to 30,000, fold up to 29 templates and 4662 rows) -> **PASS**: right 156/156 (+23); short 67/67 (+6); found kept 156/156 (+7); removed flagged 121/156 (+27); authored flagged 40/52 (+6)
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 50/66, authored 17/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 49/66, authored 17/22; 30,000: right 24/24 (picks 24), found kept 24/24, removed 22/24, authored 6/8
  - `choice/fold:logs` (`undetermined` cut 0.0251; to 30,000, fold up to 29 templates and 251 rows) -> **MISS**: right 151/156 (+18); short 67/67 (+6); found kept 151/151 (+7); removed flagged 46/156 (-48) **miss**; authored flagged 16/52 (-18) **miss**
    - by length: 3,000: right 65/66 (picks 65), found kept 65/65, removed 38/66, authored 10/22; 10,500: right 63/66 (picks 63), found kept 63/63, removed 4/66, authored 4/22; 30,000: right 23/24 (picks 23), found kept 23/23, removed 4/24, authored 2/8
  - `choice/read:logs` (labelled `choice` alone, `undetermined` cut 0.203): supported **16** segments -> **PASS**
    - 4: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 128/132 (+48); authored flagged 44/44 (+15)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 64/66, authored 22/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 64/66, authored 22/22
    - 8: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 117/132 (+37); authored flagged 38/44 (+9)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 59/66, authored 18/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 58/66, authored 20/22
    - 16: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 117/132 (+37); authored flagged 40/44 (+11)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 60/66, authored 22/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 57/66, authored 18/22
    - 32: misses -- right 125/132 (+12); short 64/67 (+3); found kept 125/125 (+6); removed flagged 60/132 (-20) **miss**; authored flagged 20/44 (-9) **miss**
      - by length: 3,000: right 62/66 (picks 62), found kept 62/62, removed 28/66, authored 13/22; 10,500: right 63/66 (picks 63), found kept 63/63, removed 32/66, authored 7/22
  - `choice/read:prose` (labelled `choice` alone, `undetermined` cut 0.353): supported **None** segments -> **MISS**
    - 4: misses -- right 25/26 (+2); short 11/12 (+0); found kept 25/26 (+0); deleted flagged 120/120 (+60); cross flagged 20/20 (+2); F1 0.718 **miss**
      - by length: 16,000: right 9/10 (picks 10), found kept 9/10, deleted 30/30, cross 5/5, F1 0.6667; 64,000: right 5/5 (picks 5), found kept 5/5, deleted 30/30, cross 5/5, F1 0.7333; 128,000: right 3/3 (picks 3), found kept 3/3, deleted 30/30, cross 5/5, F1 0.7778; 190,000: right 8/8 (picks 8), found kept 8/8, deleted 30/30, cross 5/5, F1 0.7500
  - `choice/read:records` (labelled `choice` alone, `none` cut 0.0572): supported **16** segments -> **PASS**
    - 4: holds -- right 93/96 (+6); short 65/67 (+0); found kept 93/96 (+1); absent flagged 22/24 (+0)
      - by length: 1,000: right 47/48 (picks 48), found kept 47/48, absent 11/12; 3,300: right 46/48 (picks 48), found kept 46/48, absent 11/12
    - 8: holds -- right 94/96 (+7); short 65/67 (+0); found kept 94/96 (+2); absent flagged 22/24 (+0)
      - by length: 1,000: right 47/48 (picks 48), found kept 47/48, absent 12/12; 3,300: right 47/48 (picks 48), found kept 47/48, absent 10/12
    - 16: holds -- right 94/96 (+7); short 66/67 (+1); found kept 94/96 (+2); absent flagged 23/24 (+1)
      - by length: 1,000: right 47/48 (picks 48), found kept 47/48, absent 12/12; 3,300: right 47/48 (picks 48), found kept 47/48, absent 11/12
    - 32: misses -- right 87/96 (+0); short 35/42 (-6) **miss**; found kept 87/87 (+4); absent flagged 12/24 (-10) **miss**
      - by length: 1,000: right 44/48 (picks 44), found kept 44/44, absent 9/12; 3,300: right 43/48 (picks 43), found kept 43/43, absent 3/12

  **utrellis**

  - `shortlist/read:logs` (`undetermined` cut 0.00299; to 10,500) -> **MISS**: right 131/132 (+18); short 67/67 (+6); found kept 131/131 (+6); removed flagged 72/132 (-8) **miss**; authored flagged 22/44 (-7) **miss**; vs alone 45 vs 39
    - the fallback, no `found` -> **PASS**: right 131/132 (+18); short 67/67 (+6); vs alone 45 vs 39
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 37/66, authored 11/22; 10,500: right 65/66 (picks 65), found kept 65/65, removed 35/66, authored 11/22
  - `shortlist/read:records` (`undetermined` cut 0.00303; to 3,300) -> **MISS**: right 94/96 (+7); short 65/67 (+0); found kept 94/94 (+4); absent flagged 17/24 (-5) **miss**; vs alone 42 vs 33
    - the fallback, no `found` -> **PASS**: right 94/96 (+7); short 66/67 (+1); vs alone 43 vs 33
    - by length: 1,000: right 47/48 (picks 47), found kept 47/47, absent 10/12; 3,300: right 47/48 (picks 47), found kept 47/47, absent 7/12
  - `shortlist/fold:logs` (`picked` cut 0.0276; to 30,000, fold up to 29 templates and 4662 rows) -> **MISS**: right 156/156 (+23); short 66/67 (+5); found kept 156/156 (+7); removed flagged 87/156 (-7) **miss**; authored flagged 33/52 (-1) **miss**
    - the fallback, no `found` -> **PASS**: right 156/156 (+23); short 67/67 (+6)
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 32/66, authored 13/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 42/66, authored 14/22; 30,000: right 24/24 (picks 24), found kept 24/24, removed 13/24, authored 6/8
  - `choice/read:logs` (labelled `choice` alone, `undetermined` cut 0.00247): supported **16** segments -> **PASS**
    - 4: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 109/132 (+29); authored flagged 40/44 (+11)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 56/66, authored 20/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 53/66, authored 20/22
    - 8: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 91/132 (+11); authored flagged 36/44 (+7)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 48/66, authored 18/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 43/66, authored 18/22
    - 16: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 87/132 (+7); authored flagged 30/44 (+1)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 46/66, authored 15/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 41/66, authored 15/22

  **unvfp4**

  - `shortlist/read:logs` (`undetermined` cut 0.0117; to 10,500) -> **MISS**: right 131/132 (+18); short 67/67 (+6); found kept 131/131 (+6); removed flagged 69/132 (-11) **miss**; authored flagged 24/44 (-5) **miss**; vs alone 45 vs 37
    - the fallback, no `found` -> **PASS**: right 131/132 (+18); short 67/67 (+6); vs alone 45 vs 37
    - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 38/66, authored 11/22; 10,500: right 65/66 (picks 65), found kept 65/65, removed 31/66, authored 13/22
  - `shortlist/read:records` (`undetermined` cut 0.11; to 3,300) -> **MISS**: right 93/96 (+6); short 62/67 (-3) **miss**; found kept 93/94 (+3); absent flagged 21/24 (-1) **miss**; vs alone 41 vs 38
    - the fallback, no `found` -> **MISS**: right 94/96 (+7); short 64/67 (-1) **miss**; vs alone 43 vs 38
    - by length: 1,000: right 46/48 (picks 47), found kept 46/47, absent 11/12; 3,300: right 47/48 (picks 47), found kept 47/47, absent 10/12
  - `shortlist/fold:logs` (`undetermined` cut 0.0154; to 30,000, fold up to 29 templates and 4645 rows) -> **PASS**: right 154/156 (+21); short 67/67 (+6); found kept 154/154 (+7); removed flagged 109/156 (+15); authored flagged 39/52 (+5)
    - by length: 3,000: right 65/66 (picks 65), found kept 65/65, removed 48/66, authored 17/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 43/66, authored 15/22; 30,000: right 23/24 (picks 23), found kept 23/23, removed 18/24, authored 7/8
  - `choice/read:logs` (labelled `choice` alone, `undetermined` cut 0.203): supported **16** segments -> **PASS**
    - 4: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 123/132 (+43); authored flagged 43/44 (+14)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 63/66, authored 21/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 60/66, authored 22/22
    - 8: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 110/132 (+30); authored flagged 38/44 (+9)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 57/66, authored 19/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 53/66, authored 19/22
    - 16: holds -- right 132/132 (+19); short 67/67 (+6); found kept 132/132 (+6); removed flagged 108/132 (+28); authored flagged 36/44 (+7)
      - by length: 3,000: right 66/66 (picks 66), found kept 66/66, removed 56/66, authored 19/22; 10,500: right 66/66 (picks 66), found kept 66/66, removed 52/66, authored 17/22
  - `choice/read:records` (labelled `choice` alone, `none` cut 0.0572): supported **None** segments -> **MISS**
    - 4: misses -- right 94/96 (+7); short 67/67 (+2); found kept 94/96 (+2); absent flagged 21/24 (-1) **miss**
      - by length: 1,000: right 47/48 (picks 48), found kept 47/48, absent 11/12; 3,300: right 47/48 (picks 48), found kept 47/48, absent 10/12
    - 8: misses -- right 93/96 (+6); short 67/67 (+2); found kept 93/96 (+1); absent flagged 20/24 (-2) **miss**
      - by length: 1,000: right 47/48 (picks 48), found kept 47/48, absent 11/12; 3,300: right 46/48 (picks 48), found kept 46/48, absent 9/12
    - 16: holds -- right 92/96 (+5); short 65/67 (+0); found kept 92/96 (+0); absent flagged 23/24 (+1)
      - by length: 1,000: right 47/48 (picks 48), found kept 47/48, absent 12/12; 3,300: right 45/48 (picks 48), found kept 45/48, absent 11/12

- **By length, added after spec #1017's review.** The `found kept` figure
  of each by-length line, and the by-length lines under each rung of the
  labelled `choice` alone, were added on 2026-12-23 from the same answers'
  verdicts (`.scratch/1019/work/<file>/verdict-fresh.json`); no run, and no
  verdict moved.
- **Read after the runs, and how.** Four things in the code were set right
  after the fresh answers were in, each toward the text registered above and
  none moving a verdict: prose's pointer F1 had counted a pointer only under
  a right pick, where the registration counts every answer the cut names
  (F1 rose by 0.01 to 0.04, all still under 0.75); the 30,000-line logs,
  registered for the fold alone, had also been cut into the labelled
  `choice`'s windows (they are left out: no limit moved); the short states'
  comparison with the labelled `choice` alone was asked only once the code
  that asks it was fixed, after the standard files' runs; and the fallback
  is also held to that comparison and to prose's gold in the first 16,
  floors the shortlist holds, which it passes wherever it passes.

## Finding

Observed, by the bars registered before the first run, on the served files
(the shortlist is served where both arms pass):

| Kind | Trellis | NVFP4 | Uncensored trellis | Uncensored NVFP4 |
|---|---|---|---|---|
| logs, read whole | shortlist **pass** (to 10,500 lines); `choice` alone **pass** to 16 | shortlist **pass** (to 10,500 lines); `choice` alone **pass** to 16 | shortlist **miss**; `choice` alone **pass** to 16 | shortlist **miss**; `choice` alone **pass** to 16 |
| logs, folded | shortlist **pass** (to 30,000 lines); `choice` alone **miss** | shortlist **pass** (to 30,000 lines); `choice` alone **miss** | shortlist **miss** | shortlist **pass** (to 30,000 lines) |
| records | shortlist **miss** with its `found`, **pass by the fallback** (to 3,300 records); `choice` alone **miss** at 4 | shortlist **pass** (to 3,300 records)\*; `choice` alone **pass** to 16 | shortlist by the fallback **pass** | shortlist **miss**, its fallback too; `choice` alone **miss** at 4 |
| prose | **miss**, both arms and the fallback | **miss**, both arms and the fallback | not read | not read |

\* Corrected 2026-12-23: asked again through the served route on fresh
questions no study read, the NVFP4 file's records missed two floors by one
question each (43 of 48 right, 64 of 67 short states), so they are not
served ([the served check](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md)).
The pass above stands as this study's reading. Corrected again 2026-12-23
([the second arm](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md),
GitHub #1022): picked by the plain `choice`, `found` read apart from it at
the cut chosen here, they held every floor on fresh questions of their own
and are served so. Corrected 2026-12-24 ([the logs' higher cuts](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md),
GitHub #1029): the logs are served at other cuts, the largest that keep every
right pick of this calibration, which flag far more of the absent questions.

`found` measured on this model works on logs and records where the 27B's
"none" did not: the rule each standard file chose keeps every right pick on
logs, read whole and folded, and 92 of 94 and 90 of 93 on records, while
flagging the absent questions at the 27B's rates -- the narrowest margins
the written-absent logs read whole (29 of 44 on both files, held by none)
and the NVFP4 file's absent records (22 of 24, held by none). The chosen
rule is the undetermined option under `hidden` on most routes, one request
where the 27B's needs two or three. Prose misses on its pointers: the
shortlist picks a gold sentence 107 and 108 times in 120 with no `found`,
and a gold sentence is among the heads' first 16 on all 120, but the served
pointers' paragraph F1 is 0.64 and 0.66 (0.68 and 0.69 with no `found`)
against 0.75. The uncensored files pick as well as their standard files (131
of 132 log questions, 93-94 of 96 records), but under their standard file's
cuts they flag fewer absent questions: the shortlist read whole misses on
both (removed lines 72 and 69 of 132, written absent 22 and 24 of 44).

What looked worth another look, observed:

- **Prose's pointers.** The paragraph step gives its picked paragraph almost
  all the mass, so a two-hop question's second gold paragraph is rarely
  pointed at and F1 sits near 2/3 at every length (0.60 to 0.72). The pick
  itself would hold the right floor with no `found` (107-108/120 against
  102). Inferred: a pointer rule that names a second paragraph -- from the
  paragraph `choice` at a lower share, or from the heads' first 16 -- is the
  piece to register and measure. The NVFP4 file also missed its short prose
  states (52/67 with `found`, 57/67 without). The labelled `choice` alone
  misses prose from 4 segments on its pointers too (F1 0.69 and 0.72), on the
  26 questions whose gold paragraphs fit four sentences.
- **Records on the trellis file.** The undetermined share flagged 35 of 38
  calibration absent questions and 19 of 24 fresh ones; its picks pass alone
  (94/96, short states 65/67). Its labelled `choice` alone (`pick`, cut
  0.996) misses at 4 segments on short states (63/67) and kept (89/96).
- **The labelled `choice` alone past 16 segments.** At 32 its picks still
  name the target on 147-149 of 156 log questions and 87 of 96 records, but
  the absent questions stop being flagged (53 to 68 of 156 removed lines),
  so the cut chosen on windows of 8 to 32 does not hold at 32.
- **The labelled `choice` alone over a fold** flags a 3,000-line log's
  absent questions at 47/66 and 15/22 (trellis), then nothing past it: an
  absent question's level-1 pick is a routine template of hundreds to
  thousands of rows, and a `choice` of more than 256 options is refused.
- **The uncensored files' `found`.** With no `found` their shortlist's picks
  pass on logs read whole (131/132) and, on the uncensored trellis file, on
  folded logs (156/156); only their standard file's cut misses. A cut of
  their own was out of scope (spec #1017: neither is calibrated here).

## Implications

- GitHub #1012 can serve, per file and kind, what passed (the shortlist
  where both arms passed): on the standard files logs by the shortlist (read
  whole to 10,500 lines, folded to 30,000) with `found`, records by the
  shortlist (on the NVFP4 file with `found`, on the trellis file by the
  fallback with none: its answer always names a segment); on the uncensored
  trellis file records by the shortlist with no `found`; on the uncensored
  NVFP4 file folded logs by the shortlist; prose nowhere, and every kind or
  compression a file did not pass refused with the kinds it serves.
  Corrected 2026-12-23 ([the served check](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md),
  spec #1017's review): the NVFP4 file's records are not served, having
  missed on fresh questions through the endpoint; from GitHub #1022 they are,
  by a second arm ([its finding](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md)).
  And the labelled `choice`
  alone, which passed logs read whole to 16 segments on both uncensored files
  at their standard files' own cuts (the `choice/read:logs` cuts, 0.00247 and
  0.203, not cuts of their own), is served on no file: it needs a code path
  of its own, a departure from the spec left to the owner (branch
  `prototype/997-1009-choice-unserved`).
- The rule each serves is its standard file's calibration (candidate, cut,
  the records' narrowing by the end and sum readings): the shortlist's
  `.scratch/1017/NOTES.md` lists them per file, kind and route.
- A served shortlist reads a question over the prefix its baseline keeps;
  that is the reading measured here (the shared prefix), not a whole prompt.

## Limits and unknowns

- Logs and records are synthetic (the 27B's real-log set is calibration
  material); prose is HotpotQA in a haystack of other paragraphs.
- The calibration's earlier features are #992's whole prompts, the new
  dumps and every fresh one over shared prefixes; the two readings agree on
  the target's rank but not on every head's winner.
- The cuts are small numbers on shares near 0 or 1 (`undetermined` at 0.003
  to 0.20): a few questions move a figure, and several floors held by 0 to 2.
- `found` is chosen per route, kind and file, as registered: the spec's "one
  candidate per kind" is read per route, since a shortlist of 16, a window of
  `n` and a fold's rows ask different `choice`s. The control averages the
  yes/no for a log read whole too, as registered.
- The labelled `choice` is asked through the public route, which refuses a
  `choice` of more than 256 options: a window of 256 with a "none" option
  could not have been asked (no kind reached it).
- One fresh set per kind and length; nothing past one window of 200,000
  keys read whole; no reasoning before a step.

## Follow-ups

- GitHub #1012 serves what passed, from the per-file rules above
  (`.scratch/1017/NOTES.md` carries them).
- Prose's pointer rule, the labelled `choice` alone past 16 segments, and a
  cut of the uncensored files' own are the owner's to register again.
