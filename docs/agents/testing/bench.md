# Benches

`ignis-bench` measures an engine through its OpenAI-compatible endpoint:
ignis, or another engine beside it. No bench decides a gate: an artifact or a
route is admitted by ADR 0082's legs, and the phase gates against the
reference engine, with the ratios `g2`, `g3-gate`, `g4-gate` and `g5-gate`
still print (1.5, 99%), are past work. What is below is what runs today.

## The measuring rule

A number that compares two engines, or two builds of ignis, holds only when
both sides were measured in one session, on cold-prefix samples, each pooled
over at least two independent launches. The rule and its reasons are in the
opening comment of `crates/bench/src/lib.rs`; in a run it means:

- **One session.** Both sides run back to back, on the same machine, under
  one `--session` value. `g2`, `g3-gate`, `g4-gate` and `g5-gate` refuse
  records of different sessions, so a record from another day is never one
  side of a comparison.
- **Cold prefixes.** Nothing to do: `ttft`, `g3` and `g5` generate a prompt
  of their own for every sample and void a sample the engine did not compute
  whole. [Measure a launch once](#the-multimodal-ttft-cell-github-181).
- **Two launches a side.** Stop the server and start it again between the
  launches: one launch picks its own throughput band, up to 17% from another
  launch of the same build
  ([finding](../../findings/2026-09-10-one-process-launch-picks-its-own-throughput-band.md)).
  `g4-gate` and `g5-gate` take every launch (`--ours` and `--ref`, repeated)
  and refuse fewer than two a side; `ttft-pool` pools one side's `ttft`
  records for `g2`; `g3-gate` takes one record a side, so run it once per
  pair of launches and read the two together.
- **Each engine as it is served.** Give `--profile` what the engine was
  launched with, and `--note` what is unequal between the sides: it is
  recorded beside the result, never corrected for.

One process holds the card at a time (ADR 0006,
[who holds the card](../testing.md#who-holds-the-card)), so the sides run one
after the other. Each ignis leg of a bench runs with the loop guard off, and
takes the engine shape it needs as load options; both rules are in
[testing.md](../testing.md#gpu-tests-that-compare-output-or-load-an-option).

## TTFT: `ttft`, `ttft-pool` and `g2` (GitHub #87)

`ignis-bench ttft` measures time to first token at an **exact** prompt
length against any OpenAI-compatible endpoint, `ttft-pool` pools one side's
launches into one record, and `ignis-bench g2` compares two records: the
ratio of the medians per cell.

Every sample — the warmup included — gets its own deterministically
generated prompt, distinct from the first content token, from the other
cells' prompts too ([every prompt of a run is its own](#every-prompt-of-a-run-is-its-own-github-426-443)),
and reads the engine's own computed-prefill-token count back to prove the
prefix was cold. A sample whose computed prefill is not the prompt's own length is
**void** and fails its cell, and `g2` refuses a verdict over a record with
a void sample, a missing cell, or a session that does not match its
counterpart's.

A comparison of two builds of ignis, A and B, in one session:

```powershell
$Session = "ttft-$(Get-Date -Format yyyyMMddTHHmmssZ)"
$Artifact = "F:\ai\q38\ninfer-models\qwen3_8_27b_nvfp4full-v2.ninfer"

# 1. Per side, twice: start the server (make gpu-run, below), measure, stop it.
cargo run -p ignis-bench -- ttft `
  --endpoint http://127.0.0.1:8000 --artifact $Artifact `
  --cells 8192,32768 --label a --profile "hq-e8-2b KV, 1024 chunk" `
  --session $Session --out .scratch/ttft-a-1.json

# 2. Pool each side's launches.
cargo run -p ignis-bench -- ttft-pool `
  --launch .scratch/ttft-a-1.json --launch .scratch/ttft-a-2.json `
  --out .scratch/ttft-a.json

# 3. Compare. `--note` records what is *not* equal between the two sides,
#    rather than correcting for it.
cargo run -p ignis-bench -- g2 `
  --ours .scratch/ttft-b.json --ref .scratch/ttft-a.json `
  --out .scratch/ttft-b-vs-a.json
```

Another engine is a side like any other: its own endpoint, label and profile.
`ttft-pool` refuses launches of different sessions, labels, engines, profiles,
`--max-tokens` or cells, one launch given twice (the same `date`), a record
already pooled, and a launch with a failed cell.

## The multimodal TTFT cell (GitHub #181)

`ignis-bench ttft --image <png>` adds one cell to a TTFT record: a fixed image
plus a short question (`--image-question`, default "Describe what this
screenshot shows in one sentence."), sent as content parts — the text first,
then the image as a `data:` URI. An error detector for the whole vision path,
not a gate. With `--image`, `--cells` may be omitted.

The committed image is `crates/bench/tests/fixtures/vision_ttft/screenshot.png`,
a 1280x800 editor screenshot drawn by `tools/vision-ttft/screenshot.py`
(deterministic; re-running it is a no-op). It sits on the 32-pixel grid, so it
expands to 1,000 vision tokens and the cell is 1,027 tokens with the default
question — `crates/bench/tests/bench_cpu/ttft_image_real_frontend.rs` pins that against
the real frontend.

Cold in everything, like a text cell: each prompt (the warmup's too) starts
with its own nonce, and its image is the fixture with the top-left pixel
changed, so neither a prefix cache nor an engine's digest-keyed
preprocessing cache can serve it; the size, and so the length, is unchanged.
The record names the image (SHA-256, size, question), and `g2` refuses to pair
cells of one length over different images, or an image cell with a text cell.

A record carrying the image cell cannot be compared with one that has none, so
the image cell is measured as its own record. The session is
`scripts/vision-ttft-session.sh <out-dir>`, run from the repository root on a
free card after a release build: ignis with `--vision-enabled` and ignis
without it, **each launched twice**. Every launch writes a text record (1024, 8192 and
32768 tokens, cut from the ninfer corpus) and, with vision, an image record;
`ignis-bench ttft-pool` pools each load's two launches into one record, and
`g2` compares the pooled text records, with `--vision-enabled` against without.
The 1.5 threshold `g2` prints decides nothing; the ratio is an error detector.
Another engine is one more `launch` loop of the script, with its own command.

**Measure a launch once.** The prompts are fixed — the same nonces, the same
changed pixels — so a second `ttft`, `g3` or `g5` run against a live engine is
served from its prefix and media caches. What prompt reuse serves, ignis reports as
cached tokens (#284), and those samples come back void; a media-cache hit counts
none, and nothing catches it. Restart the engine instead.

**Watch the card's headroom.** Both ignis loads at 262,144 context with
DFlash2 took ~29.8 GiB of their own when measured, before #215 (retained
state was then sized from what was free after load), so the desktop's own VRAM decides whether the card
oversubscribes; when it does, every cell comes back slower and erratic rather
than failing. The script samples `nvidia-smi` beside every launch — distrust
one whose peak reaches the total
([finding](../../findings/2026-09-16-vision-ttft-live-live.md)).

## The KV-format A/B (GitHub #139)

What it answers: how much the hq-e8-2b KV format costs against BF16 on ignis,
and what the card is actually doing while it is paid. The 2026-09-13 run, which
also ran both formats on the reference engine to tell ignis's cost from the
format's, is
[`docs/findings/2026-09-13-hq-vs-bf16-decode-cost.md`](../../findings/2026-09-13-hq-vs-bf16-decode-cost.md);
this is how to redo its ignis legs.

**The one rule that makes it a comparison.** Give every leg the *same KV token
capacity*. A BF16 token costs 65,536 bytes against hq-e8-2b's 9,216 (7.11x, see
[hq-e8-2b KV capacity](../../findings/2026-09-11-hq-e8-2b-kv-capacity.md)), so the
same byte budget buys 7.11x more pages under hq and a "just change the format"
run confounds the format with its page count. 65,536 tokens is the value to
pick: it is 1,024 pages, the geometry spec 03's ITL table and #114's cap
arithmetic assume, and the ITL fixture's peak of 65,344 tokens fits it with 192
to spare. Under hq that means asking for the smaller pool explicitly
(`--vram-kv-pool-bytes 576M`), because its default 4 GiB buys 465,984 tokens.

For the record: shrinking the hq pool from 7,281 pages to 1,024 moved ITL p50 by
0.04% and p95 by 0.05%, so the page count is not itself a performance term —
but that is a measured result, not an assumption to skip the matching on.

Needs the GPU exclusively (ADR 0006,
[who holds the card](../testing.md#who-holds-the-card)). Two runs, ~4 minutes each. Launch the legs with the explicit commands
below: `make start` brings up the G5 configuration (262144 context, DFlash2),
a different engine from these legs. Each engine started by hand runs under
`make gpu-run` (GitHub #707): it waits for the GPU lock, runs the guard, and
the server holds the lock until it exits. `CMD` is one sh line, so the paths
take forward slashes and the artifact's path sits in single quotes.
`ignis-bench` is an HTTP client and takes no lock: the server it measures holds
it, and so does one `make start` started.

```powershell
$Artifact = "F:\ai\q38\ninfer-models\qwen3_8_27b_nvfp4full-v2.ninfer"
$Corpus   = "F:\ai\q38\ninfer\bench\fixtures\bench_corpus.ids"
cargo build --release -p ignis-server -p ignis-bench --features cuda

# Per leg: start the telemetry sampler, start the engine, run the cell, stop both.
# Stop the sampler as soon as ignis-bench exits -- see the pitfall below.
nvidia-smi --format=csv,noheader -l 1 `
  --query-gpu=timestamp,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem,temperature.gpu `
  > .scratch/gpu-<leg>.csv

# ignis, hq-e8-2b / BF16 (--model-kv-format bf16 --vram-kv-pool-bytes 4G: 65,536 BF16
# tokens; with no --vram-kv-pool-bytes the pool is the rest of the VRAM budget)
$Flags = "--server-bind 127.0.0.1:8000 --model-kv-format hq-e8-2b --model-max-context 40960 " +
  "--vram-kv-pool-bytes 576M --model-prefill-chunk 1024 --server-request-timeout 900 " +
  "--model-idle-unload 0 --model-loop-guard off"
make gpu-run CMD="./target/x86_64-pc-windows-msvc/release/ignis-server.exe --model-artifact '$Artifact' $Flags"

# the cell, once per leg
.\target\x86_64-pc-windows-msvc\release\ignis-bench.exe g3 `
  --endpoint http://127.0.0.1:8000 --artifact $Artifact --corpus $Corpus `
  --label ignis --profile "hq-e8-2b KV, 1024 chunk, max-context 40960, 65536-token pool" `
  --session "kvab-<leg>-$(Get-Date -Format yyyyMMddTHHmmssZ)" `
  --out .scratch/g3-<leg>.json
```

The engine logs the capacity it resolved, `ignis.runtime.kv_pool`'s
`page_count`. Check it says 1,024 pages / 65,536 tokens before believing the leg.

Then reduce each capture over the ITL cell, which is the last cell a `g3` run
measures and whose length the record itself states
(`window_end_ms - window_start_ms`):

```powershell
python scripts/gpu-telemetry-summary.py .scratch/gpu-<leg>.csv --label "<leg> ITL" --last 90
```

**Pitfall: a sampler left running past the cell dilutes the window.** Idle
samples pull the means down hard — the same hq leg reads 96% util / 306 W over
its ITL cell and 83% / 274 W if eleven seconds of idle tail are included. Stop
the sampler when the bench exits, or pass `--from`/`--to` instead of `--last`.

**Pitfall: a cold machine is not a measurement.** The first `g3` run of a
session came in 14% under the records committed the day before and converged on
them over four runs (C=1 46.6 -> 51.3 -> 51.0 -> 54.2 against 55.6). Discard the
first leg, or run one throwaway before the matrix.

**This is not a comparison by the measuring rule.** Each leg is its own session,
so `g3-gate` will refuse to build a verdict from these records, by design.
The A/B answers a question about *where time goes*; a ratio between two sides
needs them measured back to back under one `--session`.

## G3 against ignis (GitHub #426)

The ITL decode lanes send each engine the one EOS control it is asked by:
`ignore_eos` to an engine whose `GET /v1/models` names ignis as the owner
(`owned_by`), since ignis refuses a non-empty `logit_bias` (#288), and
`logit_bias`, the OpenAI field, to any other engine (the reference engine
accepted it without applying it:
[finding](../../findings/2026-09-13-itl-lane-terminator-race.md)). The run says
which on stderr.

## G3 on a Flash-Next load (GitHub #782)

`g3` measures Flash-Next under the `rtx5090` profile, its experts streaming
from host RAM, at five decode lanes where the profile runs three. From bash,
on a free card with about 41 GiB of host RAM free
([host RAM](../../user/configuration/host-ram.md#host-ram-for-flash-next)), a
release build of `ignis-server` (CUDA) and `ignis-bench` in the tree:

```sh
make start CUDA=1 MODEL=flash-next MAX_CONTEXT= LANES=5 LOOP_GUARD=off IDLE_UNLOAD=0 > .scratch/g3-fn-start.txt 2>&1 < /dev/null
./target/x86_64-pc-windows-msvc/release/ignis-bench.exe g3 \
  --endpoint http://127.0.0.1:8000 \
  --artifact F:/ai/models/Qwen3.8-Flash-Next-ignis/qwen3_8_flash_next_trellis_a25-v2.ninfer \
  --corpus F:/ai/q38/ninfer/bench/fixtures/bench_corpus.ids \
  --label ignis --profile "rtx5090, Flash-Next, 5 lanes" --out .scratch/g3-fn.json
make stop
```

- **Lanes: five.** An ignis load takes as many requests at once as it has
  decode lanes and refuses the next `503 engine_full`; HTTP never queues,
  and `g3` does not resend. C=4 sends four sequences at once and the ITL
  cell four decode lanes beside its prefiller, so a run needs five, and the
  profile's three would refuse C=4's fourth sequence and the ITL cell's
  fourth lane. `g3` reads the lanes the load runs off `GET /v1/models`
  (`decode_lanes`) and refuses a run that needs more before it sends
  anything, every cell failing with the lanes to start with. `LANES=5`
  passes `--qwen38flashnext-spec-decode-lanes 5`. The 27B runs eight unless
  a profile or a flag names fewer.
- **Context and pool: the profile's.** `make`'s Flash-Next start names a
  262,144-token context; `MAX_CONTEXT=` leaves it to the profile's 589,824.
  The offloaded pool is then one such context and a page per retained slot
  ([the KV pool](../../user/configuration/vram-and-kv-pool.md#the-kv-pool)),
  9,224 pages on the RTX 5090 (the load line's `kv_pool_pages`), some
  nine times the cell's peak of 1,021 pages (four lanes of 127, a
  prefiller of 513). Name no smaller pool: the load would no longer be the
  profile's. The 1,024-page geometry of
  [the KV-format A/B](#the-kv-format-ab-github-139) is the 27B's.
- **Cold.** Every prompt of the run is its own
  ([below](#every-prompt-of-a-run-is-its-own-github-426-443)), so prompt
  reuse has nothing to serve inside it, and KV-disk's files are the
  process's own, removed at shutdown
  ([KV-disk](../../user/configuration/kv-disk.md)), so a restart leaves
  nothing behind. A second run on one launch is served from the first's
  prompts: [measure a launch once](#the-multimodal-ttft-cell-github-181).
- **Before the run**, `GET /v1/config/origins` says where each value came
  from: the lanes, the loop guard and idle unload from a flag, the rest from
  the profile or the default, and a config file of your own, if one is in
  place.

## Every prompt of a run is its own (GitHub #426, #443)

A `ttft`, `g3` or `g5` run generates all its prompts before its first request,
numbered across the run: `ttft`'s a set per cell in `--cells` order, the image
cell's last (`small-card`'s TTFT cells are such a run, of the cells that fit);
`g3`'s C=1, C=4, the ITL lanes, then the ITL prefillers; `g5`'s `--lanes` per
depth (one unset), the depths in order. Each prompt starts with its own nonce
and seed or, cut from a corpus, its own window, the run's windows spread evenly
over the bank (at `g5`'s three gate depths and one lane, each depth opens in its
own third of it); a window that starts with another prompt's
content is passed over for the next rotation. Then the run is proven: no two
prompts share more than the chat template's own tokens, its header and footer
together, nor a whole KV page of them, or it refuses to start, every cell
failing with an error that names the two. That bound is #426's, looser than the
header alone, and harmless: a head short of a whole 64-token page is nothing
prompt reuse can serve. So prompt reuse, on by default, has nothing an earlier
cell left behind to serve a later one from. A one-cell `ttft` run sends the
prompts it always did. The prompts are still fixed:
[measure a launch once](#the-multimodal-ttft-cell-github-181).

The nonces cycle through 26 letters, so a filler run of more than 26 prompts
(three cells at `--samples 8`) starts two of them with the same letter. Where
the tokenizer makes that letter a token of its own, a cell's own check refuses
two such prompts of one cell; the run's check admits two of different cells,
whose shared head stays within that bound.

## The rounds served, executable against executable (GitHub #778)

`make bench-round-arms` runs `ignis-bench round-arms` under the GPU lock: a
scripted A/B of the 27B's decode rounds between two release `ignis-server`
executables, which starts and stops each leg's server itself, plays the
client, prints a table and flags what looks wrong. It is an error detector, not
a gate.

```sh
make build UI=0 CARGO_INCREMENTAL=0
make bench-round-arms ROUND_ARMS_BASELINE=<baseline>/ignis-server.exe \
    ARTIFACT=<models>/qwen3_8_27b_nvfp4full-v2.ninfer ROUND_ARMS_BATCH=drafts15
```

- **The arms.** B is `ROUND_ARMS_BASELINE`; N1 is `ROUND_ARMS_BRANCH` (this
  tree's release build by default); N0 is N1's executable under
  `IGNIS_EXTENDED_ONE_PASS=0`. Copy both executables out of their trees first:
  the run hashes them at its start and refuses a leg whose executable changed.
- **The batches.** `drafts15`, `drafts7` and `plain` (`--spec-backend off`), one
  load shape each. The legs are mirrored, B N1 N0 N0 N1 B at 15 drafts and
  B N1 N1 B at 7 and plain, where no extended round runs and the switch is never
  read. `--legs`, `--reps` (2) and `--cells` in `ROUND_ARMS_ARGS` change them.
- **The pins.** Every leg's server gets an empty `--config`, the FP8 exception
  weights, a context of 262,144 at rope `none`, hq-e8-2b KV, an 8 GiB host
  pool, the Playground, idle unload and the loop guard off, ports 18778 and
  19778, `IGNIS_ROUND_TIMING=1` and no other `IGNIS_` variable.
- **The cells.** Greedy, thinking off: a conversation, a JSON answer and prose
  on one lane, and at 15 drafts the same at 2, 4 and 8 requests in flight;
  #470's 253,440-token prompt `253440A` on one lane, and at 15 drafts beside
  `253440B` and two more soups of its rule (`--prompts` keeps their landing),
  each primed alone before a timed rep so that every lane decodes from its
  retained prompt. A request reserves its prompt and its `max_tokens` whole,
  so the four long lanes generate up to 4,096 tokens each, the most that lets
  all four fit a 262,144-token load's pool and decode together.
- **Other short texts.** The `--prompts` file may give the short cells' texts
  in place of ignis's own: a `short` object with `conv`, `json` and `prose`,
  each its one-lane `messages`, its in-flight `lanes` (lane k sends the k-th
  list), `max_tokens`, an optional `in_flight_max_tokens` and an optional
  `sampling` (`temperature`, `top_p`, `top_k`, `base_seed`). A sampled lane's
  seed comes from the base seed, the rep and the lane, so each rep is a draw of
  its own and every arm draws the same ones: a sampled one-lane cell's texts are
  held alike across arms, not within one. A prompts file that does not parse
  voids the batch.
- **What it checks.** Before each leg: no build process, no other GPU process,
  the card under 8 GiB, the ports free. During it: a build process seen voids
  the batch, and no streamed chunk for `--stall` seconds (300) with a request in
  flight kills the server and voids it, since a hang in a round says nothing of
  its own. A long prompt not of 253,440 tokens, or a long lane that did not
  decode from its retained prompt, voids it too.
- **What it reports.** `summary.md` and `summary.json` in `ROUND_ARMS_OUT`, the
  legs' server logs, `gpu.csv` and the client records beside them: each cell's
  rate by arm (mean, sd, by leg), its ms a round, its shares of extended and
  mixed lane-rounds, the GPU's round periods, N1 against B and against N0 with
  the spread, the B legs' control, the one-lane texts' identity. Exit 2 means a
  flag (N1 slower than B beyond the spread, a one-lane text that differs), 1 a
  void batch.

## The decisions' table, scripted (GitHub #999)

`make bench-decisions` runs `ignis-bench decisions` against the server `make
start` is running at `BIND`: the 144 authored decisions (`fixtures/semif/`)
as `choice` questions, the entailment set's twenty `noul` cases
(`fixtures/entailment/`) and the twin set (`fixtures/twins/`, 120 questions in
pairs, [testing/decide.md](decide.md#the-twin-set-github-999)), each question
alone in a request through `/v1/decide`, one request at a time, under each
value of `undetermined` (`off`, `hidden`, `answer`, written on the request).
It is the table spec #997's tickets are measured with: #1000 (the wording and
the `hidden` default), #1001 (no value on a constrained decode), #1002 (the
reasoned decision) and #991 (the study). An error detector, not a gate: it
flags nothing and decides nothing.

```sh
make build MODEL=27b CUDA=1
make start MODEL=27b SPEC=off            # a drafter changes no decision
make bench-decisions DECISIONS_LABEL=27b DECISIONS_ARGS='--out .scratch/<n>/27b.json'
make stop
```

- **The knobs.** `DECISIONS_LABEL` names the run in the table's head, which also
  reads back the server's `decide.undetermined_wording` and its default
  `decide.undetermined` (`GET /v1/config`): the wording is the server's, so a
  wording is one start, or one `PATCH /v1/config` (the field changes live), and
  one run under its own label. `DECISIONS_ARGS` passes the flags:
  `--efforts` names the `reasoning_effort` values every question is asked
  under, `none,medium` by default: read (`none` leaves the field out) and
  reasoned at `medium`, which each served template rounds to its own default
  (the 27B's `medium`, Qwen4-35B-A3B's `high`), the spec's read-and-reasoned
  table; `--efforts none` reads alone, a run several times shorter. An effort
  the server refuses reads "not served", and one it takes without generating
  a token on a readout is a `NOTE` line; `--orders both` asks every `choice` a
  second time with its options declared in the reverse order and prints how
  much the order weighs; `--sets authored,entailment,twins` and
  `--undetermined off,hidden,answer` narrow the run; `--share-line 0.5` is where
  an undetermined share reads as "the evidence does not settle it" (#1000's
  rule); `--box-iou 0.5` the overlap a `box` needs to be right; `--fixtures`
  another copy of the sets; `--out` the report as JSON, every question's answer
  in it (`records`) beside the summaries.
- **The study's knobs (GitHub #991).** `--temperatures 1,1.5,2` reads the
  readouts (`noul`, `choice`, `score`) again at each temperature, from the
  shares served: a served share is the restricted softmax of the answer logits,
  so each share to the power 1/T, made to sum to 1 with the undetermined
  option's, is what the server reports at `model.decision_temperature` T (a
  constrained decode's other digits are not on the wire, so it is not read
  again); a table per set with the confidence buckets and the log loss of the
  right answer's share. The table of the temperature that fits best (least log
  loss, every set together, 0.1 to 10, a golden-section search over 1/T) is
  always printed. `--against <earlier.json>` reads each answer the earlier run
  gave, its log-odds against the rest then and now, the same question asked
  the same way: per set, how many changed, how many moved by more than
  `--move-line` (0.5 in log-odds by default), the mean move and the three
  largest.
  `--from <run.json>` reads a saved run again with no server (`--endpoint`
  then not needed), with `--temperatures` and `--against` as for a live one:
  `make bench-decisions DECISIONS_ARGS='--from .scratch/<n>/a.json --temperatures 1,1.4'`.
  Under `--orders both` the order table adds the two-order average, measured
  and never served: each option's two shares' mean, the answer read from it
  as the server reads one order (no value where the undetermined option's
  mean is larger, under `answer`), how often it is right, and the answers at
  0.9 or more (how many wrong) declared and averaged.
- **Reading the right answers.** One row per set, and the twins by part
  (`readout`, `numeric`, `zero count`, `spatial`), per value of
  `undetermined`. `settled right` is the questions whose evidence settles them,
  answered right: the `choice` (`null` under `answer` is wrong), the larger of a
  `noul`'s yes and no (no is `1 - noul - undetermined`), the `score`'s most
  probable level, the number (a count of zero must read 0), a `point` inside its
  object, a `box` over it. `unsettled >line` is the twins whose evidence lacks
  the detail with an undetermined share over the line, and `no value`, under
  `answer`, those the option won (a `choice` with no option, a number, a scalar
  or a point with no value: `null` in its `number`, `value` or `pixels`). `errors` is questions the engine answered with an `error`, counted
  wrong. `ms` is the whole request as the client sees it, after one
  unmeasured decision that warms the load; `out tokens` is `usage.output_tokens`
  (0 on a readout, the digits on a constrained decode, the reasoning under an
  effort).
- **Reading the twins.** Under `hidden` and `answer`, per part: the pairs whose
  two twins both carry a share, its mean lacking the detail and with it, and
  the pairs separated (over the line lacking it, under with it).
- **Reading the confidence.** Per set, every answer by its confidence: the
  `choice`'s `confidence`, the larger of a `noul`'s yes and no, the `score`'s top
  level's share, or the product of a constrained decode's digit probabilities
  (a head reading's `region.share`), times what "no value" left of its first
  step where it carries a share, and that share where it gave no value (GitHub
  #1001); `>=0.9 (wrong)` is how many answers were
  that sure and how many of them wrong. The twins count both evidences, so an
  answer the evidence does not support is a wrong one at its confidence.
- **Not a figure.** A question refused by a code that says the server does not
  serve it (`undetermined_unnameable` for a `number`, `scalar`, `point` or
  `box` under `hidden` or `answer` on a model whose tokenizer splits `null`,
  `thinking_unsupported` for an
  effort on a server without #1002, `heads_uncalibrated_after_reasoning` for an
  effort on a `point` or `box` asked of the heads by name, or a vote, that the
  load's calibration does not admit after a reasoning (#1003: on the 27B a head
  `box` and a vote; its head `point` is served after a reasoning),
  `reasoning_effort_unsupported`, `media_unsupported` or `vision_disabled` for
  an image on a load without vision, `model_unsupported`) reads
  `not served (<code>)`; a run
  where every question is refused `model_unsupported` (Flash-Next) prints that
  and exits 3. Any other refusal, or an answer of the wrong shape, is a `VOID`
  line and exit 1; a server that stops answering ends the run there, the table
  read from what was asked.
- **Qwen4-35B-A3B's trellis file, RTX 5090, 2026-12-22** (one run, `make start
  MODEL=qwen4-35b-a3b SPEC=off ARGS='--config <an empty file>'`, the `rtx5090`
  profile, no user config file, as the GPU test of #990 loads it). Under `off`:
  authored 125 of 144 right, 129 answers at 0.9 or more of which 10 wrong;
  entailment 17 of 20, wrong on cases 6, 8 and 13. The finding of #990 has
  128, 133 (10 wrong) and the same three cases: the five rows read differently
  sit at 0.59 to 0.85 and fall the other way on this start, read after other
  requests, as a readout near the line moves between loads
  ([the finding](../../findings/2026-12-19-qwen4-35b-a3b-answers-v1-decide.md)).
  The twins with their detail are right 59 of 60 (the runner's 42 read 234);
  without it 22 of the 23 numbers read 0 (the turned sign 50), 18 of them at
  0.8 or more, and under `hidden`
  the readouts' share is 0.847 lacking the detail and 0.002 with it, 25 of 29
  pairs separated. A decision took 126 ms (median) through HTTP on this
  served start, against the 33 to 36 ms the GPU test reads in process.
- **The 27B, RTX 5090, 2026-12-22** (one run, `make start SPEC=off` with the
  user's config file, FP8 exception weights). Under `off`: authored 142 of
  144, 117 answers at 0.9 or more and none wrong, its two misses at 0.51 and
  0.54; entailment 18 of 20, wrong on 13 (wrong on every arm the fixture
  records) and 16 (a watch case). The recorded figures are 118 at 0.9 or more,
  none wrong (#991) and 16 to 19 of the twenty over the fixture's fourteen arms;
  the finding's 139 authored is an earlier prompt layout's. The twins with
  their detail are right 59 of 60 (the runner's 42 read 21); without it 22 of
  the 23 numbers read 0; under `hidden` the readouts' share is 0.835 lacking
  the detail and 0.003 with it, 24 of 29 pairs separated. 82 ms a decision
  (median).
- **Pointing scenes and `locate` questions (GitHub #1021, spec #1017).** Two
  sets beside the three, `--sets pointing,locate`, both asked by the same
  `make bench-decisions` (`DECISIONS_ARGS='--sets pointing,locate --out
  .scratch/<n>/<file>.json'` for these alone; `--efforts` and `--undetermined`
  do not touch them: a `point` the heads answer refuses its own `hidden` and
  `answer`, and a `locate` keeps its own `found`, so each is asked once, plainly).
  Both are error detectors: the GPU tests (`qwen4_decide_heads_gpu.rs`, and
  #1012's locate test) hold the floors on larger sets, and the table's counts
  are read against theirs only as far as three scenes a size resolve.
  - *The scenes* are `crates/server/tests/fixtures/pointing/acceptance/<side>/`:
    three rectangles by colour a side at 1,536, 2,048, 2,560 and 3,072 px
    (2,304, 4,096, 6,400 and 9,216 image cells, under and over the NVFP4
    file's 4,096 and the trellis file's 6,400), drawn by
    `tools/pointing-scenes/rectangles.py` (`--n 3 --side <side> --seed
    2026122312NN`, NN = 01 to 04 in that order) and tracked as PNGs, about 300
    KB in all, because flat colour compresses to 25 to 40 KB a scene at these
    sizes and a tracked image is the bytes every run and every file is asked.
    Each scene is asked as a `point` with no `method` (what a caller gets: the
    heads on an image at or over the file's size, and on a smaller one the
    server enlarges to it since #1027, the chain under that), with
    `"method": "chain"` and with `"method": "head"`, each with `undetermined`
    off on the question; the first scene of a size also as a `box` with
    `"method": "head"`. A scene is a request of its own, so its first
    time is a full prefill; a later one of the same scene can resume inside
    the picture on Qwen4-35B-A3B, since #1032. The table has one row a size: the method each default answer
    named with its hits, the chain's hits, **the heads' hits beside the
    chain's on the scenes the heads answered**, the forced head ask (its hits,
    or `refused <code>` outside the file's sizes: `image_outside_head_size`),
    the box ask (`pointing_head_unavailable` on every standard file) and the
    median time of the three asks.
  - *The questions* are `crates/server/tests/fixtures/locate/acceptance.json`,
    written by `python tools/locate-sets/acceptance_set.py --out <that file>`
    (seed 20261223, the study generators' lexical and paraphrase words, a seed
    no study set used, and prose from `fixtures/locate/shortlist.json`): a log
    at 60, 250 and 1,000 lines, records at 20, 80 and 300, and prose at one
    length, 29 lines, each present and absent; `test_acceptance_set.py` holds
    the committed file to the generator's output. Every question is asked with
    its `kind` named, under the server's default compression and under the
    other compression of its kind (a log read whole, `"compression": "none"`;
    records folded, `"template_fold"`), and once with no `kind`, as `auto`
    reads it (`asked` then says `auto`). The table has one row a set, length
    and ask: the `kind/method/compression` the answers named (the kind `auto`
    resolved, where none was asked), **present** (named the target segment),
    **found present**, **absent** (named nothing), **found absent** (the
    `found` of each absent question), `no found` (answers with no `found`: on
    the 27B, a log read whole and folded records; none on Qwen4-35B-A3B),
    each refusal's code, and the
    median time. A kind or compression a file does not serve reads
    `refused <code>`, whatever the code is: the scenario never lists them.
  - *Reading it against the GPU tests.* On the files served at the spec's end:
    a head `point` answers from 6,400 cells on the trellis file and the
    uncensored trellis, from 4,096 on the NVFP4 file, and from 6,400 on the
    uncensored NVFP4 file, and on a smaller image enlarged (#1027) from 2,304
    cells on both trellis files and 2,040 on both NVFP4 files, so at every
    side here `default` and `forced head` are the heads'; under that floor
    `default` reads `chain` and `forced head` reads `refused
    image_outside_head_size`. A `box` is the chain's on every
    file. The heads' hits at three scenes a size should read the GPU test's
    rate (231 of 240 buttons at 3,072 px on the trellis file, 237 of 240 at
    2,560 on NVFP4): all three, or two of three where the chain's rate is
    also low; fewer is worth the GPU test's own run. `locate` on a Qwen4 file
    reads by the shortlist at these lengths: logs on both standard files
    (and folded logs alone on the uncensored NVFP4 file), records on all
    four files (`found` read apart from the plain `choice`'s pick, cut 0.11 on
    the NVFP4 files and 0.003028 on the trellis files, GitHub #1022,
    #1028), prose refused
    `locate_kind_unserved` everywhere. Read `found`
    against the file's own cut, not 0.5: on Qwen4 a log's is 0.9929
    (trellis) or 0.9991 (NVFP4) read whole and 0.3924 or 0.1966 folded, and
    records' are 0.11 (the NVFP4 files) and 0.003028 (the trellis files),
    so a present question's `found` sits over
    it and an absent one's under it: a present log row near 0.01 is a miss,
    and an absent one read whole can sit at 0.99 and be right (GitHub #1029).
    On a load with no retained slot a log's cuts are 0.003 to 0.03 instead
    (the guide's table gives each cut,
    `docs/user/api/decide.md`, "A `locate` on Qwen4-35B-A3B"). On the 27B every kind is
    served and the cut is 0.5. An `auto` row that resolves a short log to
    prose, and so reads `refused locate_kind_unserved` on Qwen4, is `auto`'s
    known reading of a log of a few dozen lines, not an error: the row asked
    with `"kind": "log"` beside it is the route's. A refusal where a kind is
    served and named, a method or a compression other than the file's, or an
    absent question named, is the error the scenario is there to find.
- **The GPU lock.** The server holds it, as for `bench-overtake`; the bench
  takes none. `make gpu-status` first, one run on the card at a time.

## The overtake share, scripted (GitHub #776)

`make bench-overtake` runs `ignis-bench overtake` against the server `make
start` is running at `BIND`: the acceptance scenario of
[the overtake share](../../user/configuration/context-and-speculation.md)
(`model.overtake_share`, from 0.11.3), played by the harness with no agent
session and no external client. It is an error detector, not a gate: it flags,
it decides nothing, and the share's default is the owner's decision on
numbers it helps collect.

```sh
make start                      # the server, under whatever card profile
make bench-overtake             # share 0, then the share the server runs with
make bench-overtake OVERTAKE_SHARE=20   # share 0, then 20
```

- **The scene.** A long prompt of about 120,000 tokens (`--long-tokens`) with an
  image enters first; its text is counted through the server's `/v1/tokenize`
  and is its own for each run and each invocation, so nothing of an earlier one
  is reused (the server's `cached_tokens` for it must be under 1% of the prompt,
  else the run is void). `--entry-gap` seconds later (3) a short conversation
  sends its first turn with a `read_file` tool; when the model calls it the
  harness plays the tool itself, returning one fixed file, and sends the turn
  after it. Two neighbour requests of fixed work (a 128-token count) follow
  200 ms behind the first turn and wait for a lane: neighbour 1 too big to
  overtake, a prompt of its own per run 512 tokens past the wider of the
  prefill chunk (`model.prefill_chunk` in `GET /v1/config`) and the solo width
  the load runs (`prefill_chunk_solo` of the loaded model in `GET /v1/models`,
  a number even when configured `auto`), and neighbour 2 short. A server that
  reports no solo width leaves only a numeric configured one to size by, and
  the table says neighbour 1 may then fit it. Greedy, thinking off.
- **A refusal is waited out.** Over HTTP nothing queues: a request the engine
  has no lane for is answered `503 engine_full` with a `Retry-After`, and the
  client's retry is the admission ([the API](../../user/api/index.md)). Every
  request of the scene (the long prompt, both turns, both neighbours) is
  resent after its `Retry-After`, as an OpenAI SDK resends it, with no switch:
  `replay --retry-engine-full`'s policy, on by default here. Each wait is at
  most `--retry-max-wait` seconds (30), a request is resent at most
  `--retry-max` times (100) and waits at most `--retry-total-wait` seconds in
  all (300 here, against the replay's 600: at share 0 on two lanes a neighbour
  waits out the whole long prefill, about 40 s under `rtx-16gb` on the RTX
  5090); `--retry-max 0` turns it off. Only `engine_full` is resent. A
  request's time runs from its first send, its waits included, as its client
  lives it. So a profile of two lanes (`rtx-16gb`: one stays the long prompt's,
  the conversation takes the other) measures the neighbours rather than
  voiding the run: their times hold the wait for a lane, and a turn of the
  conversation a neighbour took the lane from holds its wait too.
- **The two runs.** Share 0, then the configured share (`OVERTAKE_SHARE` or
  `--share` names another; a server whose share is 0 needs one). Each is
  switched by `PATCH /v1/config` (`model.overtake_share`) and the reload it
  begins is waited out (`--reload-timeout`, 900 s); the share is then read back
  from `GET /v1/config`, and one the server does not report back voids the
  scenario, so a run states the share it measured. The patch is written to the
  config file the server runs with, if it has one, so the key is put back as
  that file held it once a patch went out, whatever ended the scenario: its
  value when `/v1/config/origins` says the file (or an earlier patch) set the
  shared key, removed with a `null` patch when it did not, so neither the run at
  0 nor the one at the share leaves a key behind. A `--share` run on a server
  whose file had no key ends with none.
- **What it prints.** For each run, all timed by the harness (the request log's
  queue fields are not read): the short conversation's full reply, its first
  turn to the tool call included in it; the neighbours' end-to-end times; the
  long prompt's prefill, its time to first token, and its total. The change from
  share 0 to the share, the shares measured, the allowance and the decode share
  it used, neighbour 1's length, the card profile the server runs under (read
  from `/v1/config/origins`), and `--out <overtake.json>` writes the record.
  A time that holds a wait after a refusal is marked `*`, and the lines under
  the table name, per run, each request refused, how many times and how long it
  waited; the record lists them per run in `refused` (`request`, `retries`,
  `retry_wait_ms`: the waiting slept, not the refused round trips), absent
  when no request was refused.
- **The flags.** A long prompt slowed beyond what the shares allow: overtakes
  take at most `s` of its prefill time, and each overtaking call waits out the
  decode share `d` while lanes decode, so its prefill may be
  `1 / (1 - s) × 1 / (1 - d)` times its prefill at 0, plus `--margin` percent
  (10). `d` is `model.decode_share` from `GET /v1/config`, the family's own 25
  when unset: the server reports no resolved decode share, so the bench holds
  that default as a constant. When the solo width is other than the prefill
  chunk, or unknown, the long prompt's chunks change width as lanes start and
  stop decoding; the
  allowance holds no term for that, and the table says so. A short conversation that did
  not improve: its full reply at the share must be `--improve` percent shorter
  than at 0 (5). A failed request (one still refused when the retry policy
  ends, its void naming its resends, among them), a conversation that made no
  tool call, a long prompt that was not cold, or a share not taken is a void,
  not a flag. Exit 0 is
  no flag, 2 a flag, 1 a void scenario.
- **The GPU lock.** The server holds it: `make start` takes it and `make stop`
  frees it, so the bench, a client, does not take it a second time (`make
  gpu-run` would wait on the server's own lock). The target prints `make
  gpu-status` first. Only one run on the card at a time: the owner's rule is
  [who holds the card](../testing.md#who-holds-the-card).
- **A 16 GB card.** The card profile belongs to the server, not to the
  make target (`PROFILE` is the cargo profile). Start the server under the
  profile, then run the same target:

  ```sh
  make stop
  make start ARGS='--profile rtx-16gb'
  make bench-overtake
  ```

  The record names the profile the server reports. Its two lanes refuse the
  neighbours while the long prompt and the conversation hold them, and the
  bench waits the refusals out (above). The server's own load options
  (`MAX_CONTEXT`, `SPEC`, ...) are `make start`'s, as for any bench.
- **Prompts the server rejects.** The long prompt must fit the loaded context:
  under a profile that adapts the context below 120,000 tokens, give
  `--long-tokens` (in `OVERTAKE_ARGS`) a length that fits, and say so beside the
  numbers.

## Structured output, scripted (GitHub #1005)

`make bench-structured` runs `ignis-bench structured` against the server `make
start` is running at `BIND`: the same JSON answer asked free (the schema in the
prompt, no `response_format`) and held (the same prompt under `response_format`
`json_schema`), and the same tool call free (`strict: false`) and held
(`strict: true`), each alone at one lane and beside other requests (three free
chat streams that decode for as long as the cell runs). The free JSON prompt
names the schema: a prompt that does not answers in prose and drafts worse,
which is no baseline for a JSON answer
([finding](../../findings/2026-11-13-structured-output-served-on-the-27b.md)).
The held one sends `ignis_describe_schema: false`, so the server adds no
schema block of its own and the two render one prompt (`server_cpu`'s
`the_benchs_free_and_held_json_answers_render_the_same_prompt`); they differ
in the grammar alone, and `tok/answer` shows where it made the held text
another. An error detector, not a gate: it flags drafts lost beside a held
request and decides nothing.

```sh
make build MODEL=27b CUDA=1
make start MODEL=27b SPEC=dflash2        # then SPEC=mtp, then SPEC=off
make bench-structured STRUCTURED_LABEL=dflash2 STRUCTURED_ARGS='--out .scratch/1005/dflash2.json'
make stop
```

One run is one server start, so "each drafter and none" is three starts, each
with its own `make stop` after. The table names the drafter the server reports
(`GET /v1/config`, `spec.<family>.backend` and its window) beside
`STRUCTURED_LABEL`, so a table kept apart from its start still says which it was.

- **Reading the table.** One row a cell. `tok/s` is a text answer's decode rate
  (tokens after the first over the time after it); a tool call arrives whole,
  so its rate runs over the whole request, prefill included, free and held
  alike. `held/free` is the held cell's rate over its free twin's, the number to
  read: the 27B's recorded one is 0.98 at one lane with DFlash2 (a described
  schema's answer against the same prompt told), and 1.00 where the two answers
  are the same text; a free answer that is prose is no twin. Absolute rates move
  with whatever else holds the card, ratios within one run do not. `parsed` is
  how many answers are a JSON object (a free answer in a code fence is not).
  `misses/100tok` is the sampled tokens the grammar rejected and repaired
  (`ignis_structured_misses_total`, per 100 answer tokens; 0.41 recorded with
  the schema described). The server's counters and the neighbours' tokens are
  read over the measured requests' window alone, from after the entry gap to
  the last measured reply, the neighbours' tail left out. `neighbours tok/s`
  is each stream's rate beside it over that window, `drafted/tok` the tokens
  the server drafted over every token the window wrote (the measured
  request's and the neighbours'), and `accepted` the share of the drafts the
  server accepted (`ignis_speculative_accepted_tokens_total` over
  `_drafted_`): the server's, not per request. Below each kind, **drafts
  kept** is `drafted/tok` beside the held request over beside the free one: a
  held request that turns the rounds beside it plain leaves its neighbours
  next to no draft, which the accepted share cannot show, and under
  `--drafts-kept-floor` (0.5) the run prints a `FLAG` and exits 2. `-` is a
  figure the server does not export (no speculation, no metrics, nothing
  held).
- **The 27B, RTX 5090, 2026-12-22** (the card shared with compiles, so only
  the ratios count; three requests a cell, six agree within 0.01). `held/free`
  JSON answer alone / beside, tool call alone / beside: DFlash2 0.89 / 0.98,
  1.10 / 1.03; MTP 1.04 / 0.95, 1.13 / 1.01; no drafter 1.00 / 1.01, 1.05 /
  1.01. The recorded 0.98 at one lane (a described schema against the same
  prompt told, per-case 0.89 to 1.01) holds beside other requests and with no
  drafter; alone with DFlash2 the free answer here is not the held text (the
  schema's own block changes it), which is the low end of that spread. Misses
  0.65 to 0.88 per 100 tokens held (0.41 recorded, a different prompt set).
  This run predates the one prompt: the held request still had the server's
  schema block, and drafts kept was the accepted share over the whole cell,
  entry gap and tail included. Over the one prompt (2026-12-22, spec #997's
  integration at `6251472a7`, each load started with an empty config file,
  one hold of the card) DFlash2 reads 1.084 / 0.955 for the JSON answer and
  1.211 / 1.025 for the tool call. The free JSON answer, which parses too, is
  still another text than the held one (314.0 tokens against 235.0 alone,
  201.0 against 235.0 beside): the grammar makes it so, not the prompt, and
  that ratio is no twin's. Drafts kept 0.88 (JSON answer) and 1.01 (tool
  call); misses 1.28 per 100 tokens held.
- **Qwen4-35B-A3B, RTX 5090, NVFP4 file, 2026-12-22** (GitHub #994 and
  #1008, over the one prompt, in the same hold of the card as the 27B's read
  above). `held/free` JSON answer alone / beside: MTP 0.978 / 0.988, DFlash2
  1.020 / 1.026; tool call alone / beside: MTP 1.133 / 0.994, DFlash2 1.130 /
  1.043, the same 60 tokens a request held and free. The JSON answer is 467.0
  tokens free against 453.0 held at one lane, no free one parsing as a bare
  JSON object. Drafts kept 1.10 (MTP) and 1.04 (DFlash2) for the JSON answer,
  1.04 and 1.02 for the tool call; misses 0.88 per 100 tokens held
  ([the JSON answer's finding](../../findings/2026-12-22-qwen4-35b-a3b-holds-an-answer-to-its-schema-with-its-drafts-kept.md),
  [the tool call's](../../findings/2026-12-22-qwen4-35b-a3b-holds-a-tools-call-between-its-two-call-tokens.md),
  which keep their first reads, on two prompts, as corrected).
  `make start MODEL=qwen4-35b-a3b SPEC=dflash2` needs `DRAFT_TOKENS=7`: the
  window the profile gives the MTP head is the head's.
- **Flash-Next, RTX 5090, 2026-12-23** (GitHub #994, #581; `make start
  MODEL=flash-next SPEC=mtp LANES=4`, an empty config file: four lanes so
  the three neighbours and the measured request run at once). `held/free`
  JSON answer alone / beside: 1.096 / 1.031, the held answer another text
  (221.0 tokens against 153.0, both parsing); drafts kept 1.26; misses 0.45
  per 100 tokens held. Its tool-call rows hold nothing: `strict` is inert
  on Flash-Next, so the "held" cell is the free call sent again
  ([finding](../../findings/2026-12-23-flash-next-holds-an-answer-to-its-schema-with-its-mtp-head.md)).
- **A model that does not serve it.** A held request refused
  `model_unsupported` (Qwen4-35B-A3B and Flash-Next before #994) is
  not a figure: the kind is reported as not served, and when both kinds are the
  run prints that and exits 3, with no table.
- **Flags.** `--repeats` (3) measured requests a cell, `--neighbours` (3),
  `--neighbour-tokens` (256), `--answer-tokens` (512), `--entry-gap` (1.5 s the
  neighbours decode alone first), `--metrics <url>|off` (the listener
  `GET /v1/config` names), `--drafts-kept-floor` (0.5), `--out` the report as
  JSON (`ignis-structured/2`), and the replay's `--retry-max`,
  `--retry-max-wait`, `--retry-total-wait` for a `503 engine_full`. Exit 0
  ok, 1 void (a request failed or came back empty), 2 flagged (drafts lost
  beside a held request), 3 not served.
- **The GPU lock.** The server holds it, as for `bench-overtake`; the bench takes
  none. `make gpu-status` first, one run on the card at a time.

## The expert cache levers, scripted (GitHub #787)

`make bench-expert-cache` runs `ignis-bench expert-cache` under the GPU lock:
Flash-Next's two expert cache levers,
[the split's rebalancing](../../user/configuration/vram-and-kv-pool.md#the-expert-caches-split)
and [the ring lent to the cache](../../user/configuration/vram-and-kv-pool.md#the-staging-ring-lent-to-the-expert-cache)
(from 0.11.3), off and on at a 16 GB and a 32 GB load, and the verdict against
spec #781's thresholds. It is an error detector, not a gate: it flags, it
decides nothing. It launches the load itself, so it runs on a free card, with
about 41 GiB of host RAM free
([host RAM](../../user/configuration/host-ram.md#host-ram-for-flash-next)):

```sh
make build CUDA=1
make bench-expert-cache MODEL=flash-next EXPERT_CACHE_LOAD=16gb
make bench-expert-cache MODEL=flash-next EXPERT_CACHE_LOAD=32gb EXPERT_CACHE_CORPUS=<bank.ids>
```

`32gb` requires `EXPERT_CACHE_CORPUS`, the token bank g3 cuts its prompts from
(the one [G3 on a Flash-Next load](#g3-on-a-flash-next-load-github-782) uses);
no default names one.

- **The loads.** `16gb` is #526's settings at a 16 GB card's budget: no
  profile, a budget of 14.672 GiB (15,753,940,042 bytes), a context of 131,072,
  a prefill chunk and solo width of 2,048, a 130K-token KV pool, the expert
  cache allowed below its floor, one lane, speculation off. `32gb` is the
  `rtx5090` profile as users get it, MTP named on top at two drafts. Both run
  `MODEL=flash-next`'s `ARTIFACT` from `EXPERT_CACHE_SERVER` (this tree's
  release build) with an empty config file (`config.yaml` in the output,
  emptied at every launch), the Playground, idle unload and the loop guard
  off, ports 18787 and 19787 and no `IGNIS_` variable. Neither names a lever
  or the lanes on its command line: a flag outranks the patches.
  `--server-arg <word>` (in `EXPERT_CACHE_ARGS`, once a word) adds a flag
  after the load's, and the record names it.
- **The arms.** Off is `vram.expert_rebalance` and `vram.expert_lend` false.
  On is both at their defaults; on `32gb` once with
  `vram.expert_lend_after_rounds` at 0 and once at 16. Each is switched by
  `PATCH /v1/config`, the reload it begins waited out (`--reload-timeout`,
  900 s), and the lever fields are read back from `GET /v1/config`, the record
  and the table naming them. A field that is not the arm's, a reload that does
  not end `switched` in `GET /v1/models`' `last_switch`, or a patch answered
  without a reload after the launch's first visit (its cells would meet the
  caches the visit before filled) voids the visit, none of its cells run. A
  build that shows no lever fields runs only the off arm (`--off-only`).
- **The passes.** Two (`--passes`), each a launch of its own whose visits run
  in the reverse order of the pass before; every figure is the mean of its
  arm's passes.
- **The cells.** Each visit runs `small-card`'s cells (time to first token at
  8K and 64K, `--ttft-cells`; the decode sets with their expert block and the
  levers' series), and, in the first pass, one greedy capture of the canary
  suite an arm. On `32gb` small-card runs at each `lend_after` value, then the
  g3 leg at off and at each value: C=1, C=4 and the ITL cell
  ([G3 on a Flash-Next load](#g3-on-a-flash-next-load-github-782)), its
  prompts cut from `EXPERT_CACHE_CORPUS`, the lanes patched to five
  (`spec.qwen38flashnext.decode_lanes`) for it and given back to the profile's
  three for small-card. A cell that fails or has a void sample voids the run.
  A visit whose metrics listener shows no VRAM plan lines after its cells is
  void too: the plan lines' identity is one of the verdict's rows, and a run
  that cannot hold it has not passed it.
- **The verdict.** Each threshold is a flag:

  | Row | Holds when | Flag |
  |---|---|---|
  | greedy tokens, each on arm against off | identical | |
  | VRAM plan lines, each leg's visits | identical for equal budgets; for a moved budget, `expert_cache` alone moves, by the difference | |
  | 16 GB decode bytes per token | on ≤ 0.85 × off | `--bytes-per-token-max` |
  | 16 GB pooled decode | on ≥ 1.08 × off | `--decode-16gb-min` |
  | 32 GB pooled decode, each `lend_after` value | on ≥ 0.97 × off | `--decode-32gb-min` |
  | g3 ITL p99 | on ≤ 1.10 × off | `--itl-p99-max` |
  | g3 C=1 and C=4 | on ≥ 0.97 × off | `--g3-speed-min` |
  | time to first token at 8K and 64K | on within 3% of off, either way | `--ttft-within-pct` |

  Pooled decode is every decode sample's tokens over their decode time, the
  coding, agent and long sets together; bytes per token is the expert bytes
  those sets' decode phase moved over the same tokens (#526's reading,
  [the levers measured](../../findings/2026-11-11-flash-next-expert-cache-levers-on-the-research-build.md)).
  On `32gb` a line under the table names the
  `vram.expert_lend_after_rounds` value that wins: of the values whose ITL p99
  meets g3's threshold the lower p99, an equal one going to small-card's
  higher pooled decode, with its C=1 and C=4 results beside it; when neither
  value meets the threshold the line says so.
- **The plan lines and the budget.** Each reload re-plans from the VRAM free at that
  moment, so the budget a plan was made for (`ignis_vram_budget_bytes`, recorded
  in each visit as `budget_bytes`) may move between two visits of one launch
  (the short pass on the RTX 5090 saw 30,443,679,744 move to 30,431,096,832
  between g3's off and on). The plan rule gives the difference to the expert
  cache: equal budgets must give identical lines; moved budgets pass only when
  `expert_cache` differs by exactly the budget's difference and no other line
  moves, the row saying "budget moved by N bytes"; anything else flags the line.
  A record without the budget is held to identical lines. `compare` reads the
  off arms the same way.
- **The baseline.** `--off-only` runs the off arm alone, on a build with or
  without the lever fields: a build of main before the port as the base, the
  ported build as the new. `ignis-bench expert-cache compare` holds the new
  record's pooled decode within 3% of the base's either way
  (`--decode-within-pct`), the greedy tokens and the VRAM plan lines identical:

  ```sh
  make bench-expert-cache MODEL=flash-next EXPERT_CACHE_LOAD=16gb EXPERT_CACHE_ARGS=--off-only \
      EXPERT_CACHE_SERVER=<base>/ignis-server.exe EXPERT_CACHE_OUT=.scratch/expert-cache/16gb-base
  make bench-expert-cache MODEL=flash-next EXPERT_CACHE_LOAD=16gb EXPERT_CACHE_ARGS=--off-only \
      EXPERT_CACHE_OUT=.scratch/expert-cache/16gb-new
  ./target/x86_64-pc-windows-msvc/release/ignis-bench.exe expert-cache compare \
      --base .scratch/expert-cache/16gb-base/expert-cache.json \
      --new .scratch/expert-cache/16gb-new/expert-cache.json
  ```

- **What it writes.** In `EXPERT_CACHE_OUT` (`.scratch/expert-cache/<load>`):
  `expert-cache.json`, the record, written after every visit; `verdict.txt`,
  the table as printed; per pass the server's command line and logs, per visit
  `small-card.json`, `g3.json` and `capture.json`. Exit 0 is no flag, 2 a
  flag, 1 a void run.

## Qwen4-35B-A3B measured, scripted (GitHub #807)

`make bench-qwen4` runs `ignis-bench qwen4` under the GPU lock: it measures
Qwen4-35B-A3B on the card, prints one table, and names the defaults the
`rtx5090` profile takes from it, each with its reason. It launches every load
itself, with the MTP companion beside the artifact:

```sh
make build CUDA=1
make bench-qwen4 MODEL=qwen4-35b-a3b ARTIFACT=<qwen4_35b_a3b_...-v2.ninfer>
```

It starts nothing while another process uses the card: the lock's holder, an
ignis or ninfer process, or any process that computes on the card (`nvidia-smi
pmon`'s type `C`, which no desktop application has) is named in the refusal.

- **The launches**, a column each. `spec off` and `spec on` (the model's own
  MTP head) at 1, 2, 4 and 8 lanes, with a context of 131,072 and a chunk of
  1,024; `chunk <n>`, the same at 2,048, 4,096 and 8,192; `chosen`, the
  defaults those chose, at the native 1,048,576 tokens of context; `16 GB`, a
  16 GB card's budget (15,753,940,042 bytes) at one lane and a context of
  131,072; `16 GB longest`, the same at the longest context that fits. The last
  three try a context the card refuses 65,536 tokens shorter, until one loads; a
  load refused for another reason is not measured, and says why.
- **The cells.** Decode is the same eight requests for code at every number of
  lanes, as many at once as there are lanes, their tokens over the time they
  decode together. Time to first token is a cold prompt of 8,192 tokens, as
  many at once, and one of 65,536 alone. `chosen` answers one request that all
  but fills its context.
- **The choices.** Speculation is on when it decodes 1.03 times faster alone
  and costs no other number of lanes more than 3%; the lanes are the last step
  that still decodes 1.05 times faster together; the chunk is the smallest
  within 1.10 of the best time to first token at both lengths; the context is
  `chosen`'s, once it answered. A default with a figure missing is not chosen.
- **The 16 GB card.** Usable is the `16 GB` launch decoding at least 20 tok/s
  with a context of at least 65,536 tokens, and needing at most 24 GiB of free
  RAM; `16 GB longest` shows what a longer context costs. A run that misses
  one, or did not load, says it is not usable and that the owner decides before
  anything is uploaded.
- **What it writes.** In `QWEN4_OUT` (`.scratch/qwen4`): `qwen4.json`, the
  record, written after every launch; `table.md`, what it printed; per launch
  the server's command line and logs. Each threshold is a flag, and a saved
  record is judged again without the card:
  `ignis-bench qwen4 --from .scratch/qwen4/qwen4.json --decode-16gb-min 15`.
  Exit 0 is every default chosen and the 16 GB card usable, 2 a 16 GB card that
  is not, 1 something not measured.

## Two builds compared on Qwen4-35B-A3B, scripted (GitHub #811)

`make bench-qwen4-compare` runs `ignis-bench qwen4-compare` under the GPU lock,
waiting for it: it starts two builds of the server on Qwen4-35B-A3B, prints one
table of which writes faster and answers sooner, and a second of where the time
of each goes. Every change of spec #810 shows with it that it pays:

```sh
make build CUDA=1
make bench-qwen4-compare MODEL=qwen4-35b-a3b ARTIFACT=<qwen4_35b_a3b_...-v2.ninfer> \
  QWEN4_BASELINE=<the release ignis-server compared against>
```

`QWEN4_CANDIDATE` is this tree's release build unless named. Without
`QWEN4_BASELINE` the one build is measured alone, started as often: the run that
records a baseline.

- **The starts.** For each way of drafting (no drafting, the MTP head at 2 drafts,
  DFlash2 at 7), each build is started twice (`--starts`), in mirrored order:
  baseline, candidate, candidate, baseline. Every start has the same flags,
  whatever the builds' profiles say: the `rtx5090` profile, a context of 262,144
  tokens, hq-e8-2b KV, a prefill chunk of 2,048, 8 lanes (or the most requests
  at once, past 8) and the whole n-gram table in RAM. A build that refuses
  DFlash2 naming it is skipped for it, and the table says so with the refusal.
  `--drafting` lists the ways (`off,mtp,dflash2`), and a drafter may name the
  row budget its lanes share (`dflash2:rows=7`, `--spec-draft-rows`): an arm of
  its own, with its own table, so that one build tries how many lanes draft
  (GitHub #817); or its window (`mtp:drafts=3`, `--spec-draft-tokens`, GitHub
  #882), or both (`mtp:drafts=3:rows=8`). `--16gb` runs a 16 GB card's plan
  (GitHub #929): the `rtx-16gb` profile at the context of 262,144 tokens, 4
  lanes, the MTP head at 2 drafts, vision as the profile has it, the whole
  n-gram table in RAM where the host has room (as every profile has it, and
  every start, whole card or not) and KV-disk's files under the run's
  directory, in the VRAM
  budget the RTX 5060 Ti 16 GB planned in under Linux, 15,004,925,952 bytes,
  less the CUDA context it measured there, 139,591,680, plus this host's: the
  context counts in the budget and is about 452 MB on the RTX 5090 under
  Windows, so the bytes for everything else, the expert cache among them, are
  the card's. The bench cannot know this host's context before a load: the
  first load is given the server's own figure, and one that measured another
  (its plan line's `cuda_context_bytes`) is started again on it, once; the
  build's later starts, and its start under the profiler, are given it. A load
  that still misses the card's budget voids the run. The tables print the plan
  each load ran: its budget and CUDA context, its context, lanes, solo width
  and expert cache; and its start under the profiler's, whose log the
  profiler keeps, by the server's metrics, flagged where it is not the card's
  budget. A load under the profiler measures a larger CUDA context, the
  profiler's part in it: one that misses the card's budget is asked nothing
  and started again on the context it measured, once, and the later builds'
  starts under the profiler are given it. `--12gb` runs a 12 GB card's plan
  (GitHub #936) the same way: the `rtx-12gb` profile at 262,144 tokens, its 4
  lanes, the MTP head at 2 drafts and its 4,096-token prefill chunk, to which
  both builds' solo width is pinned, in the budget the RTX 5070 planned in
  under Linux on spec #853's rental, 11.81 GB as its record kept it (11,810,000,000
  bytes, to 10 MB), less a CUDA context of 139,591,680 bytes, the RTX 5060 Ti
  16 GB's (the RTX 5070's was not recorded), plus this host's.
  `--baseline-arg <word>` and `--candidate-arg <word>` (GitHub #880), each
  repeated once per word, add words to that build's command line after these
  flags, and the tables name the build with them: one server against itself
  with a setting on and off, e.g. `--baseline <exe> --candidate <exe>
  --candidate-arg --model-prefill-dense-activations --candidate-arg fp8`. The
  server keeps the last of a flag given twice, so a build's words override the
  run's: every start pins the solo width (`--model-prefill-chunk-solo`, the
  prefill chunk while no lane is decoding) to the prompt chunk, 2,048 (4,096
  at `--12gb`), and `--candidate-arg --model-prefill-chunk-solo
  --candidate-arg 8192` gives the candidate its own. A candidate that chooses
  its solo width itself (`auto`, GitHub #935) runs at its own default with
  `--candidate-arg --model-prefill-chunk-solo --candidate-arg auto`, the way
  to compare it against a baseline at the pinned width on a small card's plan. `--solo-widths 2048,4096,8192` (GitHub #929) starts each build at each
  width, `auto` among them if named, as a build of its own,
  `<name>-solo<width>`, its width after its own words: one run reads the
  widths side by side, and the speed options' way is the last of them.
  `--baseline-env IGNIS_<KEY>=<value>` and `--candidate-env` (GitHub #854),
  each repeated once per variable, give that build's server an `IGNIS_`
  measurement switch, on its start under the profiler too, where every other
  start runs with none but the clock's; the tables name the build with it,
  before its words. A variable that is not `IGNIS_`, or a word without `=`,
  is refused: a capture holds the profiled process's environment. One server
  against itself with a switch off and on: `--baseline <exe> --candidate
  <exe> --baseline-env IGNIS_FN_FIXED_SLOTS=0`.
- **Each build's artifact** (GitHub #850). `--baseline-artifact <file>` and
  `--candidate-artifact <file>` give a build an artifact of its own, which its
  second way with the speed options loads too; a build without one loads
  `--artifact`, which may then be left out. Two files of one model on one
  server, e.g. `--baseline <exe> --baseline-artifact <trellis .ignis>
  --candidate <exe> --candidate-artifact <NVFP4 .ignis>`: where the builds'
  artifacts differ, the record holds each build's and the tables name it
  beside the build, which is all that tells the two apart.
- **The two ways** (GitHub #886). The last build (the candidate, or the one
  build measured alone) is also started with the speed options on, its own
  words then `--speed-options on`, as a build of its own,
  `<name>-speed-options`: a column of every table, held against the build it
  is of (`candidate-speed-options against candidate`) where the others are
  held against the baseline. Its answers move bits by design, so "Answers
  identical to the baseline's" does not hold them to the baseline's; on a
  drafter they are held to its own first start without drafting. A build older than the switch refuses
  it: its starts are skipped and say so with the refusal. `--exact-only`
  (`QWEN4_COMPARE_ARGS=--exact-only` through make) runs each build exact
  alone, for a run that must stay short; `--smoke` starts
  the second way once and not under the profiler.
- **The requests.** Answers of code, JSON, conversation and prose, one request at a
  time, and at each count of `--at-once` (4 by default; `2,3,4,8` lists several)
  at temperature 0 and again at 1, in as many rounds of that count as make each
  kind of text a quarter of the requests (two rounds of 2, four of 3, one of 4 or
  8), the tokens over the rounds' time; the first token of a short prompt, of a
  cold prompt of 8,192 tokens alone and as many at once as the most of
  `--at-once`, and of one of 65,536 alone; and six of the
  recorded agent requests (`QWEN4_AGENT_TRACE`, `bench/traces/reuse-191-trace.jsonl`
  by default), spread over the session, at temperature 0 and again at 1, whose
  first tokens then come from the prompts the first pass left behind, and say so.
  Their answers are written at the server's clock, from its `first_token` mark to
  its `done` (the row says so: a record saved before #817 holds the client's span
  under the plain name): an agent's answer is mostly a tool call, which the server sends
  whole at its end and the client times as no token, so the client's own span
  made them look several times faster than one request alone writes (GitHub
  #817). A build without the clock does not say how fast it writes them.
  That file is never committed: without it the run says so and measures the
  rest, and the record holds no text of its requests, nor of their errors. A
  start that drafts and whose server counted no draft is not measured.
- **The long prompts** (GitHub #947): the prompts of 8,192 tokens alone and at
  once, of 65,536 alone and beside a short request, and the start under the
  profiler's warm-up and its cold prompts read alone are windows of the text
  bank, `crates/bench/bank/text-bank.txt.gz`: 260 files of ignis's own source
  and docs at commit `9dd6d52d` (the crates' Rust, the kernel leaf's CUDA and
  headers, the user guide and the ADRs), each whole under the `==> <path> <==`
  line `head` prints before each of several files, code and prose in turn,
  about 60% of the bytes code, 821,595 tokens by Qwen4-35B-A3B's tokenizer.
  `crates/bench/bank/text-bank.sha256` names the files in order with each one's
  sha256, and `crates/bench/src/bank.rs` says how they were chosen. A synthetic
  prompt routes Qwen4-35B-A3B's tokens to fewer distinct experts than real
  text, so it measures the expert copies smaller than a user's prompt does
  (spec #926: 30 GB of experts copied in a 65,536-token read at the 16 GB plan,
  53 GB on real text). The bench tokenizes the bank with the server's own
  tokenizer (`/v1/tokenize` with a raw prompt, `/v1/detokenize`) and cuts every
  long prompt of the run once, on the first start, each a window of the bank
  landed on its exact length, the run's windows spread over the bank; every
  start of every build then reads the same prompts. A prompt longer than the
  bank is refused, its window reading part of the bank twice. The record keeps
  each prompt's sha256 (`long_prompts`), never its text: a run with the same
  `--long-tokens`, `--longest-tokens`, `--samples`, `--at-once` and
  `--read-tokens` reads the same text, and one that changes any of them moves
  every window. `--prompts synthetic` takes the filler generator's words
  instead, as a record saved before #947 did.
- **The first table**, one for each way of drafting: each measure's mean over a
  build's starts, how far apart its starts were, and the candidate against the
  baseline. A difference inside the larger of the starts' ranges and the 95%
  interval is the same; past it, faster or slower. Under it, for a drafter, its
  drafts by position (GitHub #829), from the server's per-position counters before
  and after each kind of text written alone, each count of requests at once at
  temperature 0 and the agent requests at temperature 0, a build's starts summed:
  the rounds, the tokens a round commits, and of the rounds that verified a draft
  at each position, the share that committed it.
- **The second table**, where the time goes: writing a token, the first token of a
  long prompt, and of a short one, each request alone, on the MTP head's starts.
  The items add up to the time the client measured, and what they leave is a line
  of its own; they are ranked by size, the candidate's. The server's clock
  (`IGNIS_ROUND_TIMING=1`, which every start runs under) gives the model thread's
  parts (the CPU's work before and between rounds, the n-gram rows from RAM and
  from disk, the expert cache changing shape, starting the GPU and waking after
  it, sending the tokens) and how long the GPU worked, by its own clock: under a
  tracer the GPU looks idler than it is. The request's way in (HTTP, the chat
  template, the tokenizer) is the time from the send to the server taking it. The
  GPU's work is split by kernels (the groups below) from one more start of each
  build under Nsight Systems, whose capture holds the process's environment: the
  profiled server gets none of the user's variables, and the capture is deleted
  when its shares are read. That start reads one long prompt, so a short
  prompt's GPU work is one line, not split. The GPU's clock opens on a round's
  first copy to the card, before its launch, so the host's staging counts as GPU
  work: the line of the GPU standing idle is a floor, not the whole of it. From
  #836 the time from a round's first copy to its graph's first node (a verify
  round launches two graphs, its pass and its commit) is a line of its own,
  taken out of the GPU's work and counted in its idle time: the gap between
  the clock's opening event and an event the graph's first node records (from
  #836 a round's graph takes its inputs from mapped memory, so no copy is left
  in that gap). A build before #836 shows none. From
  #820 a decode round with part of the table in RAM gathers its n-gram rows
  after its graph's launch (with the whole table it gathers them before, as
  before #820): the n-gram lines of writing a token are host time while the GPU runs the round's
  first layers, and the GPU's wait for the rows at the n-gram gate is GPU work,
  so with the rows on disk the idle line falls whether or not the token got
  faster; read the speed. A
  build whose server writes no clock is still compared, is not started under the
  profiler, and the table says it does not say where its time goes. The groups
  (`crates/bench/src/chain_budget.rs`, `GROUPS`, from GitHub #929): the
  router (the lookahead's too), expert management (the step that finds which
  experts are on the card: the lookahead's ranking, the prefetch's and the
  demand's resolution, lending and hand-back), the expert copies, the experts,
  the dense matrices in FP8 (from GitHub #947 the W8A8 product on FP8
  activations, `gemm_w8a8_kernel`, its activations' per-token quantize, the
  shared expert's among them, and the six-bit matrices' GEMV among them), the hyper-connections, the GDN prefill (the
  vendored route's chunked kernels, its q and k norms and its tail's
  recurrence, ignis's own route, and the slot copies around the vendored one),
  the GDN layers (their convolution, gating and norm, and the rounds'
  recurrence), the QSA indexer, the QSA sparse attend, the
  KV cache's encoding and reading, the n-gram embedding, drafting,
  verification, sampling and other kernels; a new kernel is named there, with
  its test, or it is "other kernels".
- **The prompt read, stage by stage** (GitHub #929). The budget's start under
  the profiler, after its warm-up and its long prompt, reads each of
  `--read-tokens` (16,384 and 65,536 by default, `0` for none) alone, cold:
  a prompt no other request sent, its first token alone asked for, each three
  seconds after the last, so that a gap of 1.5 s with no kernel splits the
  trace's kernels into bursts and the last are these reads; the server's
  counters give the expert bytes each copied. One table for each length, each
  build's read beside the others': each group's ms of the trace (each instant
  split evenly among the kernels at work in it, the copies left out) and its
  share, from the read's first kernel to the end of its last that is no copy;
  the card idle while only the expert copies are in flight (the copy kernels
  and host-to-device copies), apart from idle with the card's own copies and
  memsets alone in flight (copies to the host, such as a prompt's state imaged
  at its publish page, copies within its memory, memsets; GitHub #951: before,
  idle with nothing in flight counted them), apart from idle with nothing in
  flight; the
  copies' bytes, their time in flight and their count. Beside each, the read
  projected onto the RTX 5060 Ti 16 GB (36 SMs at about 2,800 MHz, 448 GB/s,
  PCIe 4.0 x8 at 15.75 GB/s), each group by its class: a compute kernel by
  its grid's waves over each card's SMs (the blocks an SM holds from its
  block's threads, registers and shared memory) at each card's clock, a
  memory one by the two memories' bandwidth (the router's FP32 logits and
  its selection are memory, its logits on the tensor cores compute, at the
  measured card's tile), a fixed one, the card's own copies and the idle time
  with nothing in flight as they are; the copies at the card's link, beside
  the work, so the read is the larger of the two. The projection is from the
  RTX 5090 alone: on another card the column is empty. A read the server
  found part of already read says so; a trace with fewer bursts than reads
  names none and says why. A traced read takes longer than one served
  untraced: the table splits a read, its served time is the first table's.
  The record (`qwen4-compare.json`, each read's `stages`) names each group's
  kernels as the trace does, with their launches and their time at work, the
  longest first (GitHub #936): which route a read ran, such as the router's
  logits on the tensor cores (`router_logits_mma_kernel`). Each read's table
  ends with the expert bytes it moved per prompt token (GitHub #947).
- **Expert bytes moved per prompt token** (GitHub #947): one table, a column a
  build, of the expert bytes its server copied host to device while it read
  (its prefill counter, `ignis_expert_bytes_moved_total{phase="prefill"}`,
  before and after), over the prompt tokens it read (those it served from
  prompts read before left out), a build's starts together: each length of
  the long prompts sent alone, the recorded agent requests at temperature 0,
  and each cold prompt read alone under the profiler. A bank that routes to
  fewer experts than an agent's prompts shows itself against the agent
  requests' row.
- **The prompt chunks: graphed or eager** (GitHub #951): one table, a column
  a build, of how its server ran the prompt chunks it read, by its counters
  around each read (`ignis_prefill_chunks_total{way}`,
  `ignis_prefill_graph_failures_total`,
  `ignis_prefill_graph_host_seconds_total{part}`): chunks run as one captured
  graph and chunks launched kernel by kernel, the graphs that failed, and the
  host's time taking the graphs before their launches (capturing, updating an
  exec in place, instantiating one), during which the card has nothing of the
  chunk in flight; from a server that readies the next chunk's exec while the
  card runs the one before it (`ignis_prefill_graph_ahead_total`,
  `part="ahead"`, `ignis_prefill_graph_exec_bytes`), the chunks launched so,
  the host's time readying them and the peak the server reports for the kept
  execs' memory (planned from their node counts since GitHub #1024; a build
  before it reports the drops in the card's free memory, which other programs
  move, so the two do not compare); the
  long prompts sent alone and the agent requests at
  temperature 0, a build's starts together, then each cold prompt read alone
  under the profiler, which its stage table also gives under the idle rows.
  A build without the counters (before #951) shows none.
- **A drafted round's extra cost** (GitHub #867), under a drafter's first table:
  a verify round against a plain one, each request written alone, in ms a round
  of the GPU's clock. The server's clock gives by kind of graph (a plain round,
  a verify round's pass and its commit) how many it launched and its time from
  the first input copy to the round's end (`worked_us`), and of it to the
  graph's first node; each way of drafting a build was measured with is started
  once more under the profiler (the MTP head there drafting its whole window,
  `--spec-draft-column-cost 0`: a node trace stalls on the conditional nodes of
  the chain that decides how far it drafts), whose kernels split each kind's
  GPU time. The rows: the verify columns by stage (a pass's time in each group
  less a plain round's), the drafter (the commit graph's next drafts) and the
  commit (its verify kernels, folding and restoring the state), and the
  graphs' wait for their first nodes, two graphs against one; they add up to
  the extra over a plain round. Where a trace is missing its part is one row,
  not split by kernels, and the reason is printed under the table. A record
  saved before #867 has no time by kind of graph and shows no such table.
- **The answers** (GitHub #867). Each request sent alone at temperature 0 (each
  kind of text, the short prompt, the long prompts alone, the agent requests)
  keeps the sha256 of its answer (its text, its reasoning, its tool calls'
  names and arguments) and its tokens, never its text. Under each first
  table, "Answers identical to the baseline's": for each build, of its starts'
  answers, how many are the baseline's first start's, and on a drafter, of
  no drafting's, the build's own first start's; the others are named by
  kind and number, never by text, and a request one of the two did not answer
  is "answered by one alone". Any difference is listed under `ANSWERS DIFFER`
  above the first table, before any timing: on Qwen4-35B-A3B a drafted round
  of up to 8 rows commits the text of a load that does not draft bit for bit
  (ADR 0056), and a served text carries no logits to show a near tie, so at
  that budget every difference is past it. Past 8 rows a difference may be a
  near tie's. It does not change the exit code. A record saved before #867 holds
  no answers and prints no such line.
- **The room for conversations** (GitHub #850). Each start keeps what its
  load's plan line (`ignis.runtime.flash_next_plan`) says: the KV pool's tokens
  and bytes, the expert cache, the VRAM budget, and the steps it adapted. A table
  gives the KV pool's tokens by way of drafting (a drafter's weights take their
  share) and build, a build's starts one by one where they differ (the card's
  free memory moves between them), held against the baseline in percent; under
  it, each build's expert cache and any step a load adapted. The run names the
  context, which no load lowers, so the context a profile's own load adapts to
  is not here. A room is no
  figure: it is not judged faster or slower and voids nothing. A record saved
  before #850 has none and prints as it did.
- **The wait beside a long prompt** (GitHub #832). Where the longest prompt is
  timed (`--longest-tokens`, 65,536 by default), each start then sends another
  prompt of that length, one no other request sends, and one second later, while
  a lane reads it, a short request (a code answer of `--reply-tokens`): its first
  token and the longest wait between its tokens are two figures, `first token of
  a short request while 65536 tokens are read` and `longest wait between a short
  request's tokens while 65536 tokens are read`, what another request waits for a
  prompt chunk. A start whose long prompt was read before the short request went
  out, or was not read whole, times neither and says so.
- **What voids it.** A load that reads another config file than the run's own
  (empty), and a compiler at work beside a start: the tables are printed under
  `VOID`. `--smoke` runs the smallest run that uses every part, one start, never a
  measurement.
- **What it writes.** In `QWEN4_COMPARE_OUT` (`.scratch/qwen4-compare`):
  `qwen4-compare.json`, the record, written after every start; `tables.md`, what it
  printed; per start the server's command line and logs. A saved record is
  printed again without the card: `ignis-bench qwen4-compare --from
  .scratch/qwen4-compare/qwen4-compare.json`. Exit 0 is a run whose figures count
  and are all there, 1 otherwise. `--keep-capture` (GitHub #951) keeps each
  start under the profiler's capture in its directory (`capture.nsys-rep`, its
  `.sqlite` export and `capture_cuda_gpu_trace.csv`) instead of deleting it,
  for a reading the tables do not make, such as which host calls the card's
  idle time with nothing in flight falls in (the `.sqlite`'s
  `CUPTI_ACTIVITY_KIND_RUNTIME`); it holds the profiled server's environment,
  which is the run's few system variables and the build's `IGNIS_` ones, and
  stays out of git (`*.nsys-rep`, and the default `--out` under `.scratch/`).

## The expert residency's step in its parts (GitHub #854)

`ignis-bench step-parts` splits the step that finds which experts are on the
card, the expert residency's at each MoE layer of a decode round, into its
parts, off a profiler's trace of a server writing. It reads a trace, not the
card: the run that makes the trace is the operator's, under the GPU lock, its
server on an empty config.

```sh
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none   --cuda-flush-interval=500 -o capture ignis-server --config empty.yaml <the load's flags>
# a warm-up request, then the requests measured; stop the server
nsys stats -q -r cuda_gpu_trace -f csv -o capture capture.nsys-rep
ignis-bench step-parts --trace capture_cuda_gpu_trace.csv --tokens <written> --skip <the warm-up's tokens>
```

The capture holds the profiled process's environment: start it with none but
what it needs, keep it out of the repository and delete it once read.

- **The rounds.** A decode round is a graph launch that samples, so the
  capture needs `--cuda-graph-trace=node`; a graph the capture's end cut
  samples nothing and is left out, and so are a prompt's kernels, launched one
  by one. `--skip` leaves out the first rounds, a warm-up's (one a token
  written at one request). The table says how many rounds it read: against
  `--tokens`, it shows a wrong `--skip`. A drafted load's rounds are not
  split: measure without drafting.
- **The parts**, a token, in ms: on the round's path, before the layer's
  experts, the resolve (the router's selection with it, on a routed decode
  round), the rebalance's check (what layer 0's resolve takes past the median
  of the round's others, on a load that rebalances), the relocation copy (the
  first timed copy of a round that has one more than its resolves) and the
  demand copy; beside the experts, on the branch the resolve forks, the
  lookahead's router (a router launched after a resolve and before the
  ranking that follows it), its ranking, the prefetch's placement and its
  copy. Each with its device time, and its time with every instant split
  between the groups at work in it, as the kernels' shares of #811 split a
  round. Then the round waiting on the previous layer's prefetch copy: what
  of the copy outlasts the layer's own router, ahead of the resolve where it
  joins the lookahead's branch first (before #860), ahead of the demand copy
  where the resolve waits only for the placement and the demand copy for the
  copy (since #860); then the routed experts' kernels and the rounds' span.
- **What it does not say.** Under the tracer a round takes about twice as
  long as served; a kernel's device time stays close (the demand copy's sum
  against `ignis_expert_residency_stall_seconds_total{phase="decode"}`, which
  the copy times on the card with no tracer, shows how close), the gaps and
  the waits do not. A part on the round's path can give back at most its
  device time; a part beside the experts at most the round's wait on it, and
  whatever its copies take from the experts beside them.

## The harness's own request deadline (GitHub #138)

Every `ignis-bench` subcommand drives its endpoint through one
`HttpEndpoint`, which sets an **explicit** per-request deadline: 1800 s by
default, and `IGNIS_BENCH_REQUEST_TIMEOUT=<seconds>` overrides it (`0`
removes it entirely). Each run prints the deadline it is using on stderr
before its first request.

This is not a knob a normal run needs — it exists because the *implicit*
one cost a gate session. `reqwest::blocking::Client::new()` carries an
undeclared 30-second total timeout that covers reading the response body,
so a streamed measurement request lives entirely inside it. The G4 needle
cell at 131,072 tokens (~30 s of prefill on this hardware) died on it
against **both** engines, every attempt, reporting `read SSE: error
decoding response body` — which reads like an engine fault and was chased
as one across four launches. The 65,536-token cell, at ~15 s, passed every
time.

Two consequences for anyone measuring here: the deadline is now the
harness's own declared number rather than a library default, and a request
that does hit it says so by name instead of surfacing as a decode error.
Raise it (or set `0`) for a cell whose legitimate wall time could approach
half an hour; never lower it to "make a run finish".
