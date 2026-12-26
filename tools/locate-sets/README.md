# Locate sets, the attention-tap harness and the scorer

The tools behind spec 18 phase A
(GitHub #274): which heads of the served 27B point into a **text** state, which
reading of them to use, and whether that is good enough for `locate` to ship.
Kept as they were run, so that recalibrating for a new artifact is a repeat and
not a new study, the way `tools/pointing-scenes/` is for `point`.

| File | What it is |
|---|---|
| `generate.py` | Writes one set: 240 questions, 80 per family, into `<out>/manifest.json`. Deterministic per `--seed` and the sets named by `--exclude` (whose HotpotQA questions it does not reuse). |
| `logs.py` | Synthetic service logs of 60, 250 and 1,000 lines (about 1.1K, 4.4K and 17.7K state tokens): one ERROR target among 3 to 8 ERROR distractors of the same shape, the rest routine traffic. |
| `records.py` | JSON arrays of 20, 80 and 300 records (about 0.9K, 3.4K and 12.9K tokens) with 5 to 8 fields: employees found by city, tickets by title, products by name. |
| `prose.py` | HotpotQA distractor dev (CC BY-SA 4.0), one line per sentence of the ten paragraphs, an empty line between paragraphs; correct on any gold supporting sentence. Downloads the dev file into `.scratch/` (never committed): the official URL first, the Hugging Face copy (`hotpotqa/hotpot_qa`) when it does not answer. |
| `common.py` | The word rules behind the lexical / paraphrase split, checked on every generated question. |
| `score.py` | Scores the harness's dumps: R1, R2 and R3, each with and without the content-free baseline, per scaffold; `dev` cross-validates on A+B and applies rule 1, `check` judges the choice on C and applies rules 2-4. Needs NumPy. |
| `profiles.py` | Spec 19's phase 0 (GitHub #276): reads a dump as *profiles* -- per head, the weight, the lift over the content-free prefill and the prior alone -- and reports token-level localisation, where each head's peak sits against the target, span-aligned averages, line offsets, head votes, a conditional logit over every head, the top-k ceiling and where lexical misses land. `extract` once per set, then `report`. Needs NumPy and SciPy, and `tokenizers` for the rare-word keys. |
| `spans.py` | Spec 19's span sets (phase 1): 300 questions whose golds are **character spans** -- a value inside a log line (`logvalue`) or a record (`recvalue`), SQuAD 2.0 answers (`squad`), HotpotQA answers inside a gold sentence (`hotspan`), several or no whole lines (`logmulti`), every supporting sentence (`hotfacts`). Downloads SQuAD 2.0 dev into `.scratch/` beside HotpotQA. |
| `generation.py` | The generation route, spec 19's comparator for spans: the same render through `/v1/chat/completions`, greedy, thinking off, and the answer searched for in the state (exact, else case- and space-folded). |
| `spanscore.py` | Scores the span harness's dumps on the key grid: gold spans onto keys, one head / vote / summed profile / segment-then-key readings chosen in CV (and nested), span F1, the generation route on the same keys, where the full row's mass goes (Q4), and the forced quote's queries. `extract` per set, then `report`. |
| `labelled.py` | The labelled `choice` route (Jev's line search) through a running server's `/v1/decide`, for rule 2's comparison, with a `noul` over the unlabelled state timed beside it. Measured, never shipped. |
| `test_score.py` | The scorer on a synthetic dump whose answer is known (`python tools/locate-sets/test_score.py`). |
| `test_spans.py`, `test_generation.py`, `test_spanscore.py` | The span sets' promises (no download), the generation route's parsing and search, and the span scorer on a synthetic dump with planted heads. |
| `test_profiles.py` | Phase 0's tables on a synthetic dump with planted heads -- an initiator, a terminator, a prior, an inside head (`python tools/locate-sets/test_profiles.py`). |
| `served.py` | Spec 18 phase B's acceptance (GitHub #275): `ask` puts a set's questions to a running server as `locate`s through `/v1/decide`, one per request; `judge` applies the registered rule -- each family's top-1 at or above D's floor rate, on the present questions a `locate` serves -- and reports top-3, the confidence AUC, the refusals past `LOCATE_MAX_KEYS` and the wall time. |
| `test_served.py` | The judge on rows whose verdict is known (`python tools/locate-sets/test_served.py`). |
| `test_sets.py` | The generators' promises — the split holds on every question, one in six absent, a seed writes the same set — and the labelled route's state (`python tools/locate-sets/test_sets.py`; no download). |
| `calibrate.py` | The whole calibration of a `locate` for a new file, as one procedure (GitHub #992, below): `extract` a dump's per-segment features, `choose` the vote's heads and the shortlist's end heads on a calibration set, `rank` fresh sets, `ask` the shortlist's last labelled `choice` through a server, `judge` the registered bars. Needs NumPy. |
| `test_calibrate.py` | The procedure on synthetic dumps with a planted sum head and end head, and its readings and renders held to the golden cases the served port is held to (`python tools/locate-sets/test_calibrate.py`). |
| `choice_ladder.py` | GitHub #1009: a `locate` by a labelled `choice` over every segment, on Qwen4-35B-A3B. `build` cuts every question of sets F, R3, P3 (with P3abs) and J3 into windows of 4 to 623 candidates around its target, `judge` holds each rung's answers (written by `crates/server/tests/qwen4_locate_choice_ladder_gpu.rs` on branch `prototype/997-1009-choice-unserved`, where the method lives unserved) to spec 22's floors and reads the limit (`docs/findings/2026-12-22-qwen4-35b-a3b-locate-by-labelled-choice.md`). |
| `test_choice_ladder.py` | The windows it cuts and the limit its judge reads (`python tools/locate-sets/test_choice_ladder.py`). |
| `found_rules.py` | GitHub #1019's registered rules, pure: `found`'s five candidates and their prefills, the cut at the 27B's absent rates, the choice of a candidate, of prose's last step and of the records' narrowing, the 27B's floors as proportions with the questions each held by, the ladder's limit and a prose window that keeps its gold paragraphs whole. |
| `test_found_rules.py` | The rules on synthetic inputs (`python tools/locate-sets/test_found_rules.py`). |
| `locate_found.py` | GitHub #1019's procedure: `sets` (the fresh sets and the calibration's new questions), `fold` (a log's level-1 texts for the harness), `narrowing`, `rank`, `run` (every request a route needs through a running server, resumable), `calibrate`, `verdict`. |
| `test_locate_found.py` | The fresh logs' promises and the routes asked of a scripted server (`python tools/locate-sets/test_locate_found.py`). |
| `qwen4_fresh_set.py` | GitHub #1012: the fresh questions of Qwen4-35B-A3B's served `locate` GPU test, `crates/server/tests/fixtures/locate/qwen4-fresh.json.gz` (short logs and records, long logs, records arrays; seeds no study used). Needs the 27B's tokenizer (`IGNIS_27B_TOKENIZER`) and the 27B's study directory, read only (`--locate`). |
| `test_qwen4_fresh_set.py` | The committed fixtures name their maker and seeds, and a removed twin is kept as the lines it changes (`python tools/locate-sets/test_qwen4_fresh_set.py`). |
| `records_apart.py` | GitHub #1022: the cut of a second arm for the NVFP4 file's records (the plain `choice` picks, `found` read apart by the `choice` under `hidden`, `found_rules.apart_cut`), read from #1019's calibration results with no request asked. Its fresh questions: `qwen4_fresh_set.py --kinds records` (`fixtures/locate/qwen4-records-fresh.json.gz`). |
| `log_cuts.py` | GitHub #1029: the logs' `found` cuts, each the largest that keeps every right calibration pick (`found_rules.keep_all_cut`), read from #1019's calibration results with no request asked. Its fresh questions: `qwen4_fresh_set.py --kinds logs` (`fixtures/locate/qwen4-logs-fresh.json.gz`). |
| `answers_at_cuts.py` | GitHub #1028, #1029: what the served `locate` GPU test's kept answers (`IGNIS_QWEN4_LOCATE_ANSWERS`) give at any cut on `found`, over all of them or its regression logs (`--first-logs 20`), with no request asked. |
| `records_prefix.py` | GitHub #1033: the fewest rounds of arrays and short states of a records set at which every floor of a file's records holds by 3 answers, read on the same kept answers. |
| `test_records_prefix.py` | Its counts and its choice on hand-made answers, and its rates held to `found_rules.py`'s and the GPU test's (`python tools/locate-sets/test_records_prefix.py`). |
| `test_answers_at_cuts.py` | Its counts on hand-made answers (`python tools/locate-sets/test_answers_at_cuts.py`). |
| `id_lookups.py` | GitHub #1031: logs whose lines of one template differ in an id, asked for one by that id, through a running server; its registered reading and five renders of the fold's level-2 rows (`docs/findings/2026-12-25-a-folded-logs-heads-drop-the-row-an-id-names.md`). |
| `test_id_lookups.py` | The set's promises: an id names one line, a seed writes the same set, an absent id is in no line (`python tools/locate-sets/test_id_lookups.py`). |
| `fold_cut.py` | GitHub #1031: the fold with ids whole against the build before it, on the same fresh questions: `sets` (ids present and absent, synthetic logs, a manifest of `r3set.py`'s real windows), `run` (each build's server in turn, resumable), `judge` (the registered bars and verdict), `refit` (a new `found` cut from the calibration set). |
| `test_fold_cut.py` | Its sets' promises, what each file is asked, the bars, the verdict and the cut on hand-made answers (`python tools/locate-sets/test_fold_cut.py`). |
| `acceptance_set.py` | GitHub #1021: the `locate` questions of `ignis-bench decisions`, `crates/server/tests/fixtures/locate/acceptance.json`. |
| `test_acceptance_set.py` | Its promises, and the committed file is its output (`python tools/locate-sets/test_acceptance_set.py`). |

The harness is `crates/server/tests/attention_head_locate_gpu.rs` (Qwen4-35B-A3B's,
GitHub #1010: `qwen4_attention_head_locate_gpu.rs`, whose dumps `score.py` reads
with the geometry their `.json` names); the prompt
and segment map it measures with are the pure functions of
`crates/server/tests/support/locate.rs`, held to tables by
`crates/server/tests/server_cpu/locate_segments.rs`.

## The split

- **Lexical**: the question shares a rare word with its target, one that
  appears in the target and in no other segment.
- **Paraphrase**, for logs and records: the question shares no content word
  with the target at all. Words are compared by their first five characters,
  so a suffix change does not pass.
- **Paraphrase**, for prose: the question shares no *rare* word with any gold
  sentence. HotpotQA's questions name their entities, and only 12 of its 7,405
  share no content word with any gold sentence, so the stricter rule cannot
  fill 40 questions. What it keeps is the point of the split: a rare-string
  matcher cannot single the gold sentence out.
- **Absent**: one question in six (13 of 80 per family) has its target
  removed — a log line replaced by routine traffic, a record by a filler
  record, the gold sentences dropped. Absent questions have no right segment;
  top-1 counts present questions, and absent ones measure only whether
  `confidence` separates the two.

## The sets

| Set | Command | Role |
|---|---|---|
| A | `generate.py --seed 20261010 --out .scratch/locate/A` | development |
| B | `generate.py --seed 20261011 --out .scratch/locate/B --exclude .scratch/locate/A` | development |
| C | `generate.py --seed 20261012 --out .scratch/locate/C --exclude .scratch/locate/A .scratch/locate/B` | check: go/no-go, reading confirmation, length ceiling, floors |
| D | `generate.py --seed 20261013 --out .scratch/locate/D --exclude .scratch/locate/A .scratch/locate/B .scratch/locate/C` | spent by spec 19's track L check (2026-09-27) |
| F | `generate.py --seed 20261014 --out .scratch/locate/F --exclude .scratch/locate/A .scratch/locate/B .scratch/locate/C .scratch/locate/D` | phase B's acceptance through `/v1/decide` (`served.py`), registered in spec 18 before it was generated |

A set used to choose something is spent for judging it. A and B choose; C
judges once; D is phase B's.

The prose questions depend on the HotpotQA file's row order as well as the
seed: A-D were drawn from the Hugging Face copy, sha256 `c20b638c…4e972f7c6`
(in full in `prose.py`).

Phase A ran on 2026-09-26 with A, B and C and ended in a **no-go**: rule 1
chose R1 (L39.h12) on the copy scaffold with the baseline, and on C it read
73.3% of the questions the labelled route answers at 91.3%
(`docs/findings/2026-09-26-locate-attention-no-go.md`). A, B and C are spent;
D was never run and is free for a fresh study, which is what any follow-up
would be: spec 19 keeps it for its track L check.

## Running phase A

1. **Generate** the four sets with the commands above.
2. **Dump every head** of A, B and C, with the GPU free
   (`make gpu-status`, `docs/agents/testing.md`):

   ```text
   IGNIS_LOCATE_SET=<abs path>/.scratch/locate/A IGNIS_LOCATE_OUT=<abs path>/.scratch/locate/dumps \
   cargo test -p ignis-server --features cuda,attn-tap --test attention_head_locate_gpu \
     -- --ignored --test-threads=1 --nocapture
   ```

   Absolute paths: cargo runs a test in its crate's directory. The KV is
   hq-e8-2b with the consumed keys by default (`IGNIS_LOCATE_KV=bf16` for a
   BF16 pool); `IGNIS_LOCATE_RESUME=1` continues a dump a crash cut short.
   Each set writes `<set>-hq.bin` (every head's scores, f16), `.jsonl` (one
   row per question) and `.json` (the rest, including the endpoint's answer
   alphabet and the first render of each scaffold).
3. **Choose on A+B**: `python tools/locate-sets/score.py dev --dumps <A-hq.json> <B-hq.json> --out dev.json`.
4. **The labelled route on C**, through the served artifact (`make start`,
   then `make stop`):
   `python tools/locate-sets/labelled.py --set .scratch/locate/C --alphabet <C-hq.json> --out C-labelled.json`.
5. **Judge on C**: `python tools/locate-sets/score.py check --choice dev.json --dumps <C-hq.json> --labelled C-labelled.json --out check.json`.
6. **Record**: the finding, and — on a go — `LOCATE_MAX_KEYS` and the floors
   in spec 18 before phase B's acceptance runs; on a no-go, spec 18 marked
   NOT IMPLEMENTED.

## Spec 19: the head vote (phase 0)

Spec 19 reads the same dumps again (`docs/findings/2026-09-27-a-head-vote-finds-the-line.md`):

1. **Extract** each development set once (a few minutes each; the tokenizer
   is the artifact's `tokenizer.json`, used only to find the rare-word keys
   of lexical questions):

   ```text
   python tools/locate-sets/profiles.py extract --dump <dumps>/A-hq.json --manifest <sets>/A/manifest.json      --tokenizer <tokenizer.json> --out <phase0>
   ```

2. **Report** on A+B (`--parts` picks tables; `combinations` is the slow one,
   about half an hour):

   ```text
   python tools/locate-sets/profiles.py report --sets <phase0>/A <phase0>/B --dumps <A-hq.json> <B-hq.json>      --manifests <A/manifest.json> <B/manifest.json> --out <phase0>/quick.json --parts quality,peaks,votes
   ```

3. **The vote** is `score.py`'s reading `vote`: its choice file is `score.py
   check`'s `--choice` (`{"choice": {"kind": "vote", "scaffold": "s2",
   "baseline": true, "method": {"reading": "vote", "heads": [...]}}}`), and
   `check` applies spec 18's rules 2-4 to it unchanged. The heads registered
   for set D are in spec 19, track L.

| Set | Role in spec 19 |
|---|---|
| A, B | development: every choice |
| C | replication only (spent by spec 18; read with the frozen vote after its registration) |
| D | track L's check, once: **go**, 146/155 against the labels' 142 (`docs/findings/2026-09-27-locate-by-head-vote-go.md`) |
| F | spec 18 phase B's acceptance through `/v1/decide`, once (`docs/findings/2026-09-27-locate-through-decide.md`) |

## Spec 19: spans (phase 1)

The harness is `crates/server/tests/attention_span_locate_gpu.rs` (the
shared capture code in `support/locate_tap.rs`); the span kind text is
`support/locate.rs::SPAN_KIND`, the same words `generation.py` asks with.

| Set | Command | Role |
|---|---|---|
| E1 | `spans.py --seed 20261020 --out .scratch/locate/E1 --cache .scratch/locate --exclude .scratch/locate/A .scratch/locate/B .scratch/locate/C .scratch/locate/D` | development |
| E2 | `spans.py --seed 20261021 --out .scratch/locate/E2 --cache .scratch/locate --exclude <A-D> .scratch/locate/E1` | development |
| E3 | `spans.py --seed 20261022 --out .scratch/locate/E3 --cache .scratch/locate --exclude <A-D> .scratch/locate/E1 .scratch/locate/E2` | track S / P check, once, after its rule is registered |

SQuAD's split is classified like prose's (a rare word shared with the
answer's paragraph, against the article's neighbouring paragraphs), so its
paraphrase half is the weaker one. SQuAD 2.0 dev is sha256
`80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`.

1. **Dump** a set (GPU; about three times spec 18's harness per question):

   ```text
   IGNIS_LOCATE_SET=<abs>/.scratch/locate/E1 IGNIS_LOCATE_OUT=<abs>/.scratch/locate/dumps \
   cargo test -p ignis-server --features cuda,attn-tap --test attention_span_locate_gpu \
     -- --ignored --test-threads=1 --nocapture
   ```

2. **The generation route** on the same set, through `make start`:
   `python tools/locate-sets/generation.py --set .scratch/locate/E1 --out E1-generation.json`.
3. **Extract, then report**:

   ```text
   python tools/locate-sets/spanscore.py extract --dump <dumps>/E1-hq.json --manifest <E1>/manifest.json --out <spans>
   python tools/locate-sets/spanscore.py report --sets <spans>/E1 <spans>/E2 --dumps <E1-hq.json> <E2-hq.json> \
     --manifests <E1/manifest.json> <E2/manifest.json> --generation <E1-generation.json> <E2-generation.json> --out spans.json
   ```

## Phase B: serving the vote, and its acceptance

`/v1/decide` answers `locate` with the vote (`ignis_core::locate`, held to
`score.py` by the golden cases `score.py golden` writes into
`crates/core/tests/fixtures/locate_vote.json`), over the render
`crates/server/src/locate.rs` writes -- the one the harness measures with,
and the one `crates/server/tests/server_cpu/decide_locate_prompt.rs` pins to set D's
recorded renders. Its acceptance, registered in spec 18 before set F existed:

```text
python tools/locate-sets/generate.py --seed 20261014 --out .scratch/locate/F --exclude <A> <B> <C> <D>
make start
python tools/locate-sets/served.py ask --set .scratch/locate/F --out F-served.json
python tools/locate-sets/labelled.py --set .scratch/locate/F --alphabet <D-hq.json> --out F-labelled.json
python tools/locate-sets/served.py judge --served F-served.json --labelled F-labelled.json --out F-acceptance.json
make stop
```

## Recalibrating for a new artifact

The served reading is the head vote (spec 19's track L), so a new artifact
repeats its procedure -- phase A's sets and harness, spec 19 phase 0's
choice -- and then phase B's acceptance:

1. **Sets.** Generate new development, check and acceptance sets like A-D
   with seeds nobody has used, each excluding the ones before it.
2. **Dumps.** Run the harness over the development and check sets on the new
   artifact, with the served render and the consumed hq keys (the defaults).
   A capture that fails its self-check is not a measurement: the test fails
   after writing the dump.
3. **Choose** the vote on the development dumps: `profiles.py extract` and
   `report --parts votes` for the heads by training hits, and the
   configuration -- scaffold, baseline, K in {1, 3, 5, 8, 16, 32} -- by
   cross-validated hits (spec 19, track L's procedure), written as a
   `vote-choice.json`. The configuration may come out differently for
   another model; the procedure decides, not the previous answer. The
   served endpoint reads the copy scaffold with the baseline: a choice
   outside that is a new reading, and a new spec.
4. **Judge** with `labelled.py` and `score.py check --choice vote-choice.json`
   on the check set, and write the new `LOCATE_MAX_KEYS` and floors down
   before the acceptance set runs.
5. **Record** the heads, in their order, and `LOCATE_MAX_KEYS` as a new row
   of `crates/core/src/locate.rs`'s table keyed to the artifact's content
   hash; regenerate the golden cases (`score.py golden`) if the reading's
   arithmetic moved; run `served.py` on a fresh acceptance set; and record
   the result as a finding.

## Calibrating a `locate` for a new file: the whole procedure (GitHub #992)

The vote's heads, the shortlist's end heads and its sum heads, chosen and
judged in one written procedure -- on the 27B the end heads came from
exploratory scripts with no written step. Written for Qwen4-35B-A3B, whose
harness is `crates/server/tests/qwen4_attention_head_locate_gpu.rs`; its
first run is `docs/findings/2026-12-22-qwen4-35b-a3b-locate-by-its-attention-heads.md`.
The reading is the one the endpoint serves: the copy scaffold less its
content-free twin, so a dump holds those two prefills only. Every choice is
made on the calibration set; the bars are written in a finding and committed
before the first dump.

1. **Sets**, with seeds nobody used, each excluding every set before it: a
   calibration and a fresh short set, and fresh long sets of prose, records
   and logs up to the window of 200,000 keys (`prosehay.py` and
   `zd_records.py` count their budgets with `IGNIS_27B_TOKENIZER`; keep the
   longest state under the window in this model's tokens, which the dump's
   `span` gives):

   ```text
   python tools/locate-sets/generate.py --seed <s1> --out .scratch/locate/<CAL> --exclude <every earlier set>
   python tools/locate-sets/generate.py --seed <s2> --out .scratch/locate/<FRESH> --exclude <every earlier set> .scratch/locate/<CAL>
   python tools/locate-sets/prosehay.py --seed <s3> --tiers 16000 64000 128000 190000 --windows 2 --per-window 6 \
     --out .scratch/locate/<P> --exclude <every earlier manifest.json>
   python tools/locate-sets/zd_records.py build --seed <s4> --lengths 1000 3300 --targets 4 --absent 1 --out .scratch/locate/<J>
   python tools/locate-sets/long.py generate --seed <s5> --lengths 3000 10500 --per 18 --out .scratch/locate/<L>
   ```

2. **Register** the bars and the manifests' sha256 in the finding, and commit
   it.
3. **Dump** every set on the file, under the GPU lock, by absolute paths. A
   question of 190K tokens writes about 250 MB (160 heads, f16, two prefills,
   two captures), so a long set is dumped in sub-sets (a manifest holding
   some of its questions) and each is extracted and deleted before the next;
   a content-free twin a window's questions share is prefilled once:

   ```text
   make gpu-run CMD='IGNIS_LOCATE_SET=<set dir> IGNIS_LOCATE_OUT=<dump dir> IGNIS_LOCATE_VARIANTS=s2,s2-na \
     IGNIS_LOCATE_ARTIFACT=<the .ignis> IGNIS_TEST_QWEN4_EXPERTS=<trellis|nvfp4> IGNIS_LOCATE_MAX_CONTEXT=<tokens> \
     cargo test -p ignis-server --features cuda,attn-tap --test qwen4_attention_head_locate_gpu -- --ignored --nocapture'
   ```

4. **Extract** each capture (`read`: the keys the attention read, `-inf`
   past 2,051 keys on the rest; `every`: every key), then delete the `.bin`s:

   ```text
   python tools/locate-sets/calibrate.py extract --dump <dump dir>/<set>-qwen4-hq.json --set <set dir> --out <set>-read.npz
   python tools/locate-sets/calibrate.py extract --dump <dump dir>/<set>-qwen4-hq-every.json --set <set dir> --out <set>-every.npz
   ```

5. **Choose** on the calibration set, per capture (`calibrate.py`'s
   docstring states the rules: the vote's K in {1, 3, 5, 8, 16, 32}, the end
   heads' K in {8, 16, 32}, both by 5-fold cross-validated hits):

   ```text
   python tools/locate-sets/calibrate.py choose --cal <CAL>-read.npz --out choice-read.json
   ```

6. **Rank** the fresh sets with that choice (a long set's sub-sets in one
   call):

   ```text
   python tools/locate-sets/calibrate.py rank --choice choice-read.json --features <FRESH>-read.npz --out FRESH-read.json
   python tools/locate-sets/calibrate.py rank --choice choice-read.json --features <P sub-sets>-read.npz --out P-read.json
   ```

7. **Ask** this model's labelled `choice` over every segment (the vote's
   comparison) and the shortlist's last `choice` over each ranking's first
   16, through a server on the same file (`ask` keeps its answers and asks
   a question with the same candidates once):

   ```text
   make start MODEL=qwen4-35b-a3b ARTIFACT=<the .ignis> UI=0
   python tools/locate-sets/labelled.py --set <FRESH> --alphabet <a dump's .json> --out FRESH-labelled.json
   python tools/locate-sets/calibrate.py ask --rank <every rank file> --set <every set dir> --alphabet <a dump's .json> --out asks.json
   make stop
   ```

8. **Judge** each capture against the registered bars:

   ```text
   python tools/locate-sets/calibrate.py judge --short FRESH-read.json --labelled FRESH-labelled.json \
     --long P-read.json J-read.json L-read.json --set <the P sub-sets' dirs> --asks asks.json --out judge-read.json
   ```

9. **After a reasoning** (GitHub #1003): ask the set the vote passed on again
   through a server on the same file, each question by `method: vote` and
   `compression: none` with `reasoning_effort` at the template's default, and
   read it against the floors it passed on, written in the finding before the
   run, as `docs/findings/2026-12-22-the-27b-heads-after-a-reasoning.md` did
   for the 27B (`decide_heads_after_reasoning_gpu.rs` is its harness). The
   shortlist's narrowing is never reasoned, so it needs no such run.
10. **Record** what passed: the vote's heads as `heads` and the end heads as
   `end_heads`, in their order, the vote's ceiling as `max_keys`, the window
   as `window_keys`, and whether the vote held its floors after a reasoning
   as `vote_after_reasoning` (`false` without that run), in a row of
   `crates/core/src/locate.rs`'s table keyed to the file's content hash; and
   the finding's figures.

| Set | Command | Role |
|---|---|---|
| Q4cal | `generate.py --seed 20261222 --exclude A B C D F` | #992: calibration on Qwen4-35B-A3B |
| Q4fresh | `generate.py --seed 20261223 --exclude A B C D F Q4cal` | #992: fresh, short |
| Q4P | `prosehay.py --seed 20261224 --tiers 16000 64000 128000 190000 --windows 2 --per-window 6`, excluding A-F, P, P2, P3, Q4cal, Q4fresh | #992: fresh, prose |
| Q4J | `zd_records.py build --seed 20261225 --lengths 1000 3300 --targets 4 --absent 1` | #992: fresh, records |
| Q4L | `long.py generate --seed 20261226 --lengths 3000 10500 --per 18` | #992: fresh, logs |

## Calibrating a `locate`'s `found`, last step and limits for a new file (GitHub #1019)

The procedure that chose Qwen4-35B-A3B's `found` rule, prose's last step,
the records' narrowing and the labelled `choice`'s number of segments
(`docs/findings/2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md`),
written so that a new file is a run and not a study. It starts from the
heads the procedure above chose (`choice-read.json`, the `read` capture) and
reuses that procedure's calibration features. Every choice is made on
calibration sets; a fresh set is read once, with what they chose; the rules
are `found_rules.py`'s and the finding registers them before the first run.

1. **Sets.** The calibration's new questions over the earlier sets' states
   (each prose window's deleted twin and questions from another window, and
   log questions written to have no answer), and fresh sets with seeds
   nobody used, at least as large as the 27B's bars' own:

   ```text
   python tools/locate-sets/locate_found.py sets --which calibration short prose records logs --out <sets> \
     --locate <the 27B's sets> --exclude <every earlier set> --q4p <the calibration's long prose sub-sets> \
     --q4short <the calibration's short sets> --tokenizer <the 27B's tokenizer.json> --hotpot <HotpotQA cache>
   python tools/locate-sets/locate_found.py fold --sets <every set holding logs> --out <sets>
   ```

2. **Dumps**, under the GPU lock, the prompts over one state sharing its
   prefix (`IGNIS_LOCATE_SHARE_PREFIX=1`: a long set costs one long prefill a
   state), then `calibrate.py extract` (the `read` capture) and the dump's
   scores deleted:

   ```text
   make gpu-run CMD='IGNIS_LOCATE_SET=<set> IGNIS_LOCATE_OUT=<dumps> IGNIS_LOCATE_VARIANTS=s2,s2-na \
     IGNIS_LOCATE_SHARE_PREFIX=1 IGNIS_LOCATE_MAX_CONTEXT=<tokens> IGNIS_LOCATE_ARTIFACT=<the .ignis> \
     IGNIS_TEST_QWEN4_EXPERTS=<trellis|nvfp4> <the harness binary> --ignored --nocapture --test-threads=1'
   python tools/locate-sets/calibrate.py extract --dump <dumps>/<set>-qwen4-hq.json --set <set> --out <set>-read.npz
   ```

3. **The records' narrowing**, on the calibration records' features
   (`narrowing`), then **rank** every calibration set (`rank`, with
   `--sentences` for prose's paragraph-heads step; `--level 1` for the
   fold's level-1 texts).
4. **Ask** every request the routes need through a release server on the
   file (`run --config <cal.json>`, resumable, four at a time, a time budget
   per leg; a fold's level 2 past 16 rows writes a set to dump and rank with
   `--level 2`, then `run` again). The configuration is a JSON file:
   `alphabet` (a dump's `.json`), `routes` (`shortlist/read`, `shortlist/fold`,
   `choice/fold`, `choice/whole`: set directories; `choice/read`: set names to
   directories), `rungs` (`{"choice/read": {"logs": [4], ...}}`), `ranks`,
   `sentences`, `level1`, `level2` (the `rank` outputs), `fold_only` (a set's
   length read folded alone), and on the fresh sets `chosen` and `short_set`;
   an uncensored file's adds `only` (the kinds each route reads).
5. **Choose** (`calibrate`): prose's last step by gold sentences picked,
   then for each route and kind the `found` candidate whose cut, at the
   27B's absent rates, keeps the most right questions -> `chosen.json`.
   Record it in the finding before the fresh run.
6. **Judge** the fresh sets with `chosen.json` alone (`run`, then
   `verdict`): every floor with the questions it held by, the fallback with
   no `found` where the shortlist missed, the labelled `choice` alone
   climbing from 4 segments kind by kind until a rung misses -- after each
   verdict, `climb --config <fresh.json> --verdict <verdict.json>` adds the
   next rung of each kind still holding (exit 0) and `run` asks it, until it
   exits 1.
7. **Record** per kind and file what passed: the arm, its `found` candidate
   and cut, the last step, the narrowing, the served length or number of
   segments, in the finding; an uncensored file is read last with its
   standard file's choices on the same fresh sets, for what its standard
   file passed.

| Set | Command | Role |
|---|---|---|
| Q4Px, Q4auth | `locate_found.py sets --which calibration` (seeds 20261231, 20261232) | #1019: calibration's new questions |
| Q5short | `generate.py --seed 20261227`, excluding A-D, F, Q4cal, Q4fresh | #1019: fresh, short |
| Q5P | `locate_found.py sets --which prose` (seed 20261228) | #1019: fresh, prose |
| Q5J | `zd_records.py build --seed 20261229 --lengths 1000 3300 --targets 8 --absent 2` | #1019: fresh, records |
| Q5L | `locate_found.py sets --which logs` (seed 20261230) | #1019: fresh, logs |
| qwen4-fresh | `qwen4_fresh_set.py` (seeds 20261243-45; 20261240-42 run 1's) | #1012: the served route's GPU test |
| qwen4-records-fresh | `qwen4_fresh_set.py --kinds records` (seeds 20261246, 20261247) | #1022: the NVFP4 file's records by a second arm |
| qwen4-trellis-records-fresh | `qwen4_fresh_set.py --kinds trellis-records` (seeds 20261250, 20261251) | #1028: the trellis file's records, `found` read apart; read once, a miss |
| qwen4-trellis-records-found | `qwen4_fresh_set.py --kinds trellis-records-found` (seeds 20261252, 20261253) | #1028: the same again, under bars written for that file |
| qwen4-nvfp4-records-margin | `qwen4_fresh_set.py --kinds nvfp4-records-margin` (seeds 20261254, 20261255) | #1033: the NVFP4 file's records, large enough to hold their floors by a margin |
| qwen4-logs-fresh | `qwen4_fresh_set.py --kinds logs` (seeds 20261248, 20261249) | #1029: logs read whole and folded, at #1019's long-set size |
