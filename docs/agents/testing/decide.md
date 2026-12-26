# Testing `/v1/decide`

## `locate` over a text state (GitHub #275, ADR 0041)

`crates/server/tests/attention_readout_text_gpu.rs` (`cuda`, `attn-tap`)
holds the leaf's rows of the served vote's 32 heads to the attention tap over
text spans of up to 4,526 keys, under BF16 and hq-e8-2b, for a question and
for its content-free twin claiming the question's retained state.
`kernel/tests/test_attention_readout.cu` has the rows arm,
`test_model_load_vision_options.cpp` the text room, and
`crates/runtime/tests/vram_plan_gpu.rs` states the room in the plan
(26,409,216 B since GitHub #278: 32 rows over the shortlist's 200,000-key
window). CPU-side: `crates/core/tests/core_cpu/locate_reading.rs` holds the vote to
`score.py`'s golden cases, `locate_segments.rs` the segmentation,
`decide_http.rs` the endpoint over the mock, and `decide_locate_prompt.rs`
(artifact present, else a skip) the served prompt to set D's recorded
renders. The acceptance runs through a live server:
`tools/locate-sets/served.py`.

The shortlist (GitHub #278, spec 22, ADR 0042): `tools/locate-sets/golden22.py`
writes the golden cases the host functions are held to — the template fold
(`crates/core/tests/core_cpu/locate_fold.rs`), the end and sum readings, windows, merges
and shortlists (`locate_readings.rs`), the labelled renders and the `found`
rules (`locate_renders.rs`), `auto` and spaced JSON
(`crates/server/tests/server_cpu/locate_auto.rs`) — from the Python the research measured
with. `decide_http.rs` holds the route over the mock (defaults, every
combination, refusals, windows with a `window_keys` set small on the load's
calibration, a fold's order of steps, the last request, sharing, fan-out,
metrics), `locate_request_log.rs` its log line, and the vote's tests ask for
`method: "vote"`, `compression: "none"` by name.
`crates/server/tests/locate_shortlist_gpu.rs` answers the synthetic fixtures'
questions on the card through `/v1/decide`, one of them past a window.

## Qwen4-35B-A3B's served `locate` (GitHub #1012, #1022, #1028, #1029, #1033)

`crates/server/tests/qwen4_locate_gpu.rs` (`full` tier) asks fresh questions
through `/v1/decide` on each standard file and holds every kind it serves to
the floors of `support/locate_floors.rs`, whose rule and regression parts
`server_cpu`'s `locate_floors.rs` holds on CPU. Of the logs it asks the short
ones and the first 20 long ones of the fixture, in its order, a number chosen
for a margin of 3 answers on every log floor on the saved answers of the whole
set's run: a regression check, no measurement. Of each file's records it asks
the first part of a set of its own chosen the same way (GitHub #1033,
`tools/locate-sets/records_prefix.py`). The trellis file's records are held to
the bars GitHub #1028 judged their `found` by and, beside them, to 44 of 46
short states right by the pick alone: a regression floor, no part of that
verdict, and the one that sees a wrong pick on a short array. The file's tests
take about 1,710 s (estimated: one run of 1,584 s on 2026-12-24, before that
floor's 197 more short states). Its variables:

- `IGNIS_QWEN4_LOCATE_ALL_LOGS=1` asks the whole log set, the one with folded
  logs of 30,000 lines, about 2,260 s (a sum of parts, never one run): for a
  change to a log's route, heads or cut.
- `IGNIS_QWEN4_LOCATE_RECORDS=all` asks the whole records sets, `2,200` their
  first two rounds of arrays and 200 short states: for a change to a records
  route, heads or cut. A part that leaves a floor under 10 questions (`1,5`)
  is refused.
- `IGNIS_QWEN4_LOCATE_KINDS=log` or `records` asks one kind alone.
- `IGNIS_QWEN4_LOCATE_ANSWERS=<file>` appends each answer to a file, which
  `tools/locate-sets/answers_at_cuts.py` reads at any cut with no request
  asked.

A floor missed is a finding, never a floor moved, and never other logs chosen.
The figures the regression logs are expected to give are in
[GitHub #1029's finding](../../findings/2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md),
the records' in
[GitHub #1033's](../../findings/2026-12-24-qwen4-35b-a3b-records-floors-held-by-a-margin.md).
**The NVFP4 file's short records states sit at their floor** (481 of 500 on
the whole set, held by 2): that floor can miss by an answer with no change to
its route. Report such a miss with that finding, never as a pass.

## Qwen4-35B-A3B's attention scores (GitHub #1010)

The program's attention-score tap (`kernel/include/ignis_fn_attention_tap.h`,
`ignis_core::fn_attn_tap`, the `attn-tap` feature) scores each of the 160
heads at a prefill's last position over a span, on the keys the attention
read and on every key. `crates/core/tests/qwen4_attention_tap_gpu.rs` holds
it to the host's `q . k / 16` from the tapped rows under BF16 and hq-e8-2b,
on a text below and past 2,051 keys and on an image.
`crates/server/tests/qwen4_attention_head_locate_gpu.rs` and
`qwen4_attention_head_point_gpu.rs` dump every head for the `locate` and
pointing calibrations, the 27B's dump layout with the model's geometry in
the `.json` (`score.py` and `engine_score.py` read it), one dump per
reading. All three are profile-`exempt`: run them by hand under the lock,
`make gpu-run CMD='cargo test -p <crate> --features cuda,attn-tap --test <file> -- --ignored --nocapture'`.

The served readout of this program (GitHub #1020, ADR 0038) is held to that
tap by `crates/runtime/tests/qwen4_attention_readout_gpu.rs` (`cuda`,
`attn-tap`, profile-`exempt` too), through `RuntimeCompute` over
`FlashNextLeaf`: under BF16 and hq-e8-2b, on a text and an image below and
past 2,051 keys, the pointing head's scores and a set's rows are the tap's
`read` reading bit for bit, a set's peaks and neighbours its argmax, and the
logits the same bits as a prefill with no readout; under hq-e8-2b it also
fails a span past the query while the prefill stands, refuses a head the
model does not have, and prints the readout's cost. Its doc comment has the
build and the run under the lock.

The `locate` calibration of this model (GitHub #992) dumps the copy scaffold
and its twin alone (`IGNIS_LOCATE_VARIANTS=s2,s2-na`, parsed by
`support/locate.rs::variants_named`, held by `server_cpu`'s
`a_dump_takes_the_variants_its_list_names_in_dump_order`), a served `.ignis`
by its path (`IGNIS_LOCATE_ARTIFACT`) and long sets past the default context
(`IGNIS_LOCATE_MAX_CONTEXT`); a twin a shared state already prefilled names
its first offset. `tools/locate-sets/calibrate.py` reads the dumps, with its
own test `test_calibrate.py`; the procedure, step by step, is in
`tools/locate-sets/README.md`.

The `locate` study of GitHub #1019 reads a state's prompts over one shared
prefix, as the served shortlist reads a question over the prefix its
baseline keeps (`IGNIS_LOCATE_SHARE_PREFIX=1`; `IGNIS_LOCATE_SHARE_MODE`
keeps the prefix as a prompt checkpoint, the default, `checkpoint-bare`, or
a host `snapshot`, which read the same bits), parsed by
`support/locate.rs::share_prefix_named` and `shared_prefix_len` and held by
`server_cpu`'s `a_dump_shares_a_states_prefix_as_its_switches_name`; the
engine's side is held by `qwen4_attention_tap_gpu.rs`'s
`under_hq_keys_a_prompt_over_a_shared_prefix_is_tapped_where_it_read_the_keys`.
`tools/locate-sets/locate_found.py` runs the study, its registered rules in
`found_rules.py`, each held by its own test (`test_found_rules.py`,
`test_locate_found.py`).

The pointing calibration of this model (GitHub #993) asks a scene's `box`
question beside its `point` (`IGNIS_POINT_KINDS=point,box`), the heads after a
reasoning (`IGNIS_POINT_REASONING=low|high|xhigh`, closed at
`IGNIS_POINT_REASONING_BUDGET` tokens as the server closes one) and a set in
parts (`IGNIS_POINT_SKIP` with `IGNIS_POINT_LIMIT`); its load is sized as the
served one, so a 4,096 px image encodes. The harness asserts what each knob
renders (the effort line, the open `<think>`, the reasoning's close).
The sizes study (GitHub #1018) writes the `read` dump alone
(`IGNIS_POINT_READINGS=read`) and dumps any file of this model
(`IGNIS_POINT_ARTIFACT=<path>`, an uncensored one among them); every dump
names its file's content hash.
`tools/pointing-scenes/calibrate.py` reads the dumps, with its own test
`test_calibrate.py`; the procedure, step by step, is in
`tools/pointing-scenes/README.md`.

## The entailment fixture

`crates/server/tests/fixtures/entailment/` is a set of 20 synthetic "does
the cited evidence support the claim?" cases for `noul`: 18 contributed,
and 19 and 20 written by ignis (provenance, ignis's corrections, its own
cases with every wording tried, and the tiers in its `NOTICE.md`). Each
case's tier follows from its logits over the fixture's arms by one rule, the
fixture's `measurement.rule`, which `tier_by_rule` in
`crates/server/tests/support/entailment.rs` applies; the fixture also
records the date, the build and every case's logit in every arm.

The arms (GitHub #675: `measurement.arms`, `support/decide_arms.rs`) name
what moves these reads: the exception weights, the context, the rope table,
the GDN prefill route, the prompt attention band and prompt reuse. None
reads a config file. A `harness` arm is the shape the test builds by hand;
a `served` arm is a start under the `rtx5090` profile with each of those
values named as a flag, resolved with no file and no environment and loaded
through the server's load path. The fourteen arms cover BF16 and FP8 on the
harness and at each one's served shape on the RTX 5090, and under each
every switch that moves a read: the rope table, the vendored GDN prefill,
the int8 band, prompt reuse off.

`decide_entailment_gpu.rs` asserts the label of the `gate` cases only, on
every arm it loads, and prints every case's p(yes) and logit; `watch` and
`known_failure` cases are printed, never asserted. `IGNIS_DECIDE_ARMS`
picks the arms, one load each: a comma list of names, or `all`; unset,
`h-bf16` and `h-fp8`, the harness under each exception weights. Each arm
ends with a `logits <arm> {...}` line in the fixture's form, and
`IGNIS_DECIDE_DRAFTS=1` also reads the recorded drafts (a `drafts <arm>
{...}` line). `decide_scalar_gpu.rs` runs on the same arms, with the same
default, and asserts every case: the balance's −0.75 too since #671 made the
spaced minus the sign, before which it read right on 3 of the 14 arms.
Every router `support/decide_arms.rs` builds answers under `undetermined:
off` (`recorded_decide`, GitHub #1000), as `qwen4_decide_gpu.rs`'s do: the
sets were recorded on that prompt, and the server's default is `hidden`.
`decide_entailment_fixture.rs` checks the set's shape on CPU: 20 cases, 19
and 20 ignis's and "yes" gates, every tier the one the rule gives from the
case's logits, every label a gate case, every arm loading the shape it
names, and every cited name a public one. A change of the numerics that
moves a watch case is not a fault: re-measure every arm
(`IGNIS_DECIDE_ARMS=all IGNIS_DECIDE_DRAFTS=1`, under 5 minutes on the RTX
5090) and the tiers follow.

## The twin set (GitHub #999)

`crates/server/tests/fixtures/twins/` is 60 questions asked of two
evidences each, written for ignis: one evidence lacks the detail that
decides the question (expected `"undetermined"`), and the same evidence with
it settles it. Half are over text and half over synthetic images, which
`generate.py` beside them draws with the standard library alone; the parts
are the questions read from the logits, numbers (an age or a total the
evidence does not give), counts whose answer is 0 kept apart as
`zero_count`, and a `point` or `box` whose object is in one image and not
the other. `NOTICE.md` says how a pair reads.

`crates/bench/tests/bench_cpu/decisions_twins.rs` holds its shape on CPU:
sixty pairs, half over images, a numeric part with its counts of zero over a
text and an image, every kind asked, a text pair's having state its lacking
state with the `detail` written in once, an image pair's two images
differing on the pixels exactly inside `region`, and every capitalized word
a listed common name or plain word. A model's answers are read by the
decisions' scenario, `make bench-decisions`, with the authored decisions
and the entailment set ([bench.md](bench.md#the-decisions-table-scripted-github-999));
`ignis_bench::decisions::sets::TwinSet` reads the fixture for a GPU test of
the server's.

## The same question asked again (GitHub #1032)

`crates/server/tests/decide_repeats_gpu.rs` (`quick` tier) asks the twin set,
arrays of 3 to 60 records, a fan-out of six lengths, every kind over a picture
of 4,000 tokens and a `locate` twice of a load that keeps what it read, and
requires the first pass's answers of the second, bit for bit; then once of a
load without retained slots, which reads every prompt whole. The pictures are
asked twice a pass, and their times printed: whole, then from a state kept
inside the picture. On the 27B no answer over a picture is held, twins
included: what is held is that none resumed inside one. It loads the 27B
(`IGNIS_ARTIFACT_27B`) and the two served
Qwen4-35B-A3B files, both in `IGNIS_QWEN4_NVFP4_DIR`, at a context it names:
the 27B's rope factor follows the context, and every answer the factor.
Where a prompt is cut is held without a card, source by source, by
`crates/core/tests/core_cpu/question_cuts.rs`; that such a cut moves no bit on
the leaf by `crates/core/tests/qwen4_resumed_prompt_gpu.rs`, run by hand.

`tools/decide-repeats/decide_repeats.py` compares two builds of the server on
the three files, start against start: answers between passes, how many are
right, and the time of each kind on text, pictures and a large picture; a run
short of anything is an error by name. On the 27B the judge also requires the
first answers over a picture to be the older build's, bit for bit. Its tests
need no card
(`python tools/decide-repeats/test_decide_repeats.py`)
([what it was written for](../../findings/2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)).

## The pointing scenes and the `locate` questions (GitHub #1021)

The same scenario asks two more sets, `--sets pointing,locate`, once each
(not under each `undetermined` and effort): `fixtures/pointing/acceptance/`,
rectangles at 1,536, 2,048, 2,560 and 3,072 px under and over each served
head size (every one a size the heads answer, as it is or enlarged, since
#1027), and `fixtures/locate/acceptance.json`, logs, records and prose at
several lengths, present and absent. They detect errors in what the server
routes and refuses; the GPU tests (`qwen4_decide_heads_gpu.rs` for `point`, `qwen4_decide_enlarged_gpu.rs` on an
image the server enlarges)
hold the floors. What each asks, the seeds, how to regenerate them and how to
read the table against the GPU tests' counts:
[bench.md](bench.md#the-decisions-table-scripted-github-999). Their shape and
the scenario's reading of every answer and refusal, over a fake server, are
`crates/bench/tests/bench_cpu/decisions.rs` (`the_scenes_read_by_size...`,
`the_locate_questions_read...`, `the_tracked_scenes_and_locate_questions...`);
the locate set's own promises, `python tools/locate-sets/test_acceptance_set.py`.

## The undetermined option's default (GitHub #1000)

`decide_undetermined_gpu.rs` asks the 144 authored decisions and the twin
set's pairs read from the logits through `/v1/decide` with no `undetermined`
anywhere, on the 27B (the `s-fp8-yarn3.5` arm) and on Qwen4-35B-A3B (the
trellis file, or the NVFP4 one under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4`), and
holds `hidden`, the server's default: every answer carries the option's
share, no `choice` comes back without an option, and the authored decisions
right and the twin pairs separated stay above the finding's counts less a
margin written before the test first ran
([the finding](../../findings/2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md)).
It reads the sets and the answers with the decisions' scenario's own code
(`ignis_bench::decisions`), so its two lines read as `make bench-decisions`'s
rows. The existing gates stay on `off` (above): a change to the option's
wording or to its default moves this test alone.

## The heads after a reasoning (GitHub #1003)

The 27B's heads are read after a reasoning only where its calibration says
they hold there (`point_after_reasoning`, `box_after_reasoning` in
`ignis_core::pointing::Calibration`, `vote_after_reasoning` in
`ignis_core::locate::LocateCalibration`), by the measurement in
`docs/findings/2026-12-22-the-27b-heads-after-a-reasoning.md`.
`decide_reasoned_http.rs` holds both outcomes over the mock, each on a load
whose calibration says it (`Server::update_active`): admitted, a head `point`,
a head `box` and a vote are read after the reasoning at their scaffold;
refused, a `point` with no `method` takes the chain and the rest are
`heads_uncalibrated_after_reasoning`. It also holds a shortlist's reasoning to
its last request's steps, and `locate_request_log.rs` its candidates to the
unreasoned ones. `locate_shortlist_gpu.rs` asks its fixture with an effort on
the card, and `decide_point_gpu.rs` holds the 27B's served reasoned head
`point` (the measurement admitted the point, not the head box nor the vote)
to the served point's bar on the pointing fixture.

`crates/server/tests/decide_heads_after_reasoning_gpu.rs` is the measurement:
built under the non-default `measurement` feature, which no profile turns on
(profile-`exempt`), its tests return at once unless
`IGNIS_HEADS_REASONING_SCENES` (a comma list of `tools/pointing-scenes/`
directories) or `IGNIS_HEADS_REASONING_SET` (a `tools/locate-sets/`
directory) is set. Each question is asked as served and at `medium` on one
load whose calibration admits the heads after a reasoning; the JSON goes to
`IGNIS_HEADS_REASONING_OUT`, `IGNIS_HEADS_REASONING_RANGE=<from>..<to>` asks a
slice so a 4096 px set fits a leg of the lock. Run it under the lock:
`make gpu-run CMD='IGNIS_HEADS_REASONING_SCENES=<abs dirs> IGNIS_HEADS_REASONING_OUT=<abs dir> cargo test -p ignis-server --features cuda,measurement --test decide_heads_after_reasoning_gpu -- --ignored --nocapture'`.
