//! ignis-bench CLI: trace-replay harness + canary suite + v1 report.
//!
//! Subcommands:
//!   `replay  --trace <trace.jsonl> --endpoint <url> [--conc N] [--scale F]
//!             [--out <run.json>] [--label L] [--as-recorded]
//!             [--temperature T --top-p P --top-k K [--sample-seed S]]
//!             [--retry-engine-full [--retry-max N] [--retry-max-wait S]
//!                                  [--retry-total-wait S]]`
//!       Re-send the JSONL trace against a running endpoint and write the run
//!       (per-request metrics) as JSON. Every option is opt-in; without them
//!       a replay is what every recorded baseline was measured with.
//!       `--temperature T --top-p P --top-k K [--sample-seed S]`: send these
//!       sampling settings on every request instead of the greedy contract
//!       (GitHub #578: a decode cell "sampled as agents sample" is
//!       `--temperature 1 --top-p 0.95 --top-k 20`). The three go together.
//!       Each request's `seed` derives from `--sample-seed` (default 0) and
//!       the line's id, so two launches send the same bodies and each line
//!       draws its own stream. The run's JSON names what was sent in its
//!       `sampling` field (absent for a greedy run). With `--as-recorded` the
//!       recorded body's own sampling fields are replaced as `temperature`
//!       and `seed` are.
//!       `--as-recorded`: a line whose `prompt` is a recorded chat request
//!       body (a JSON object with `messages`, what a real agent client sent)
//!       is sent as that body: its messages, `tools`, `tool_choice` and every
//!       other field as recorded. The harness still sets `max_tokens` (the
//!       line's), `stream`/`stream_options`, `temperature: 0` and `seed: 0`,
//!       the `class` extension and `enable_thinking` where set, and drops the
//!       recorded `model` (the server's configured model answers). Any other
//!       line is sent as one flat user message, as without the flag. Without
//!       the flag the body is that flat message, so two servers are not
//!       given the same work; baselines recorded that way compare only with
//!       replays that do not use it. The replay says how many lines it sent
//!       as recorded. The body is greedy (`temperature: 0`), so the replay is
//!       reproducible but not the client's own sampling: on a question like
//!       "does MTP pay", its acceptance is an upper bound.
//!       `--retry-engine-full`: a `503` `engine_full` (the engine has no free
//!       lane) is waited out and resent instead of recorded as a failure:
//!       the wait is the response's `Retry-After` seconds (1 s without one),
//!       bounded to `--retry-max-wait` seconds (default 30, at most 60: the
//!       server's `Retry-After` is 1 to 60 s), up to `--retry-max` resends
//!       (default 100) and `--retry-total-wait` seconds of waiting in all
//!       (default 600) per request; the budget is what usually ends a
//!       request that keeps being refused. The run records, per request,
//!       `retries` and `retry_wait_ms` (omitted when zero; the waiting slept,
//!       not the refused round trips); `ttft_ms`/`total_ms` time the attempt
//!       that was admitted, so queueing and service are told apart. Only
//!       `engine_full` is retried. `report` and `gate` print the retries and
//!       the wait per class when there are any.
//!   `canary  --endpoint <url> [--out <canary.json>]`
//!       Run the canary suite (self-consistency: sane + greedy-deterministic)
//!       against a running endpoint; ship the divergence report as JSON.
//!   `report  --ours <ours.json> --ref <ref.json>`
//!       Compare two runs and print the performance report + the 99%
//!       detector verdict (no gate, ADR 0082). Exits non-zero below it.
//!   `gate    --ours <ours.json> --ref <ref.json> --canary <canary.json>
//!             [--out <gate.json>]`
//!       The v1 acceptance artifact (ADR 0007's correctness check, no gate
//!       since ADR 0082): the performance report (the 99% threshold, per class) + the divergence report (canary
//!       self-consistency — the v1 verdict is their conjunction), shipped
//!       as a single JSON file. Exits non-zero when the v1 verdict fails.
//!   `ttft    --endpoint <url> --artifact <artifact.ninfer> --cells 8192,32768
//!             [--image <screenshot.png> [--image-question <text>]]
//!             [--samples 5] [--max-tokens 8] [--label L] [--profile P]
//!             [--session S] [--corpus <bank.ids>] [--out <record.json>]`
//!       The G2 measurement instrument (P2-05): time to first
//!       token at an exact prompt length, on cold prefixes, against any
//!       OpenAI-compatible endpoint. Writes one engine's record. `--image`
//!       adds the multimodal cell (GitHub #181): the PNG plus a short
//!       question, after the text cells; with it `--cells` may be omitted.
//!   `ttft-pool --launch <launch1.json> --launch <launch2.json> [--launch ...]
//!             --out <pooled.json>`
//!       One engine's `ttft` records from at least two independent launches
//!       of one session, pooled into one record: every sample of every
//!       launch, the median over all of them. `g2` then compares pooled
//!       records. Refuses launches of different sessions, engines, profiles,
//!       `--max-tokens` or cells, one launch given twice, a record already
//!       pooled, and a launch with a failed cell.
//!   `g2      --ours <ignis-record.json> --ref <reference-record.json>
//!             [--note <text>] [--out <verdict.json>]`
//!       The G2 verdict over two such records: the ratio of medians per
//!       cell against 1.5. Refuses a verdict when the records are not
//!       live/live (different sessions, a missing cell, a void sample).
//!   `small-card --endpoint <url> [--metrics <url>|off] [--cells 8192,65536]
//!             [--samples 3] [--decode-tokens 256] [--out <small-card.json>]`
//!       The small-card preset (spec 27b-16gb/05, #340): one command against a
//!       running server, a few minutes, ONE JSON to paste into a GitHub
//!       issue. It records the card (name, VRAM, PCIe link and its maximum,
//!       from `nvidia-smi`), the load's VRAM plan lines and shape (the metrics
//!       listener, `/v1/models` with the context, lanes and adaptations the
//!       load runs at, `/v1/models/catalog`, `/v1/config`), decode tok/s on
//!       the coding prompts (short replies, thinking off), on synthetic
//!       agent-like turns (thinking on) and on long replies (thinking off, a
//!       1,024-token cap that `--decode-tokens` does not move), each set with
//!       its own speculative counters, and TTFT at the cells (8K and 64K;
//!       the prompts are counted through the server's own `/v1/tokenize`, so
//!       no artifact is needed).
//!       `--metrics` defaults to the endpoint's host on the port of the
//!       server's `server.metrics_bind` (`/v1/config`; 9464 when it does not
//!       say); `off` skips it. A piece that cannot be read is `null` with a
//!       line in `notes`. The record carries no credentials and no paths.
//!   `overtake --endpoint <url> [--share <1..99>] [--long-tokens 120000]
//!             [--entry-gap 3] [--margin 10] [--improve 5] [--reload-timeout 900]
//!             [--image <picture.png>] [--out <overtake.json>]
//!             [--retry-max 100] [--retry-max-wait 30] [--retry-total-wait 300]`
//!       The overtake share's acceptance scenario (GitHub #776, spec #767)
//!       against a running server: a ~120K-token prompt with an image enters
//!       first, then a short conversation makes one tool call the harness plays
//!       itself, beside two neighbours; played at share 0 and at the configured
//!       share (`--share` names another), switched through `/v1/config` with a
//!       reload. Prints each run's times and flags a long prompt slowed beyond
//!       what the share allows and a short conversation that did not improve.
//!       Exit 2 flagged, 1 void. An error detector, not a gate.
//!       Every request of the scene resends a `503` `engine_full` as
//!       `--retry-engine-full` does, with no switch: the HTTP API never
//!       queues, so the retry is the admission. The replay's bounds apply,
//!       with 300 s of waiting in all; `--retry-max 0` turns it off. Its times
//!       run from its first send, and the run records each request refused.
//!   `structured --endpoint <url> [--label <run>] [--repeats 3] [--neighbours 3] [--neighbour-tokens 256]
//!             [--answer-tokens 512] [--entry-gap 1.5] [--metrics <url>|off] [--drafts-kept-floor 0.5]
//!             [--out <structured.json>] [--retry-max 100] [--retry-max-wait 30] [--retry-total-wait 300]`
//!       The structured output acceptance scenario (GitHub #1005, spec #997)
//!       against a running server: the same JSON answer free and under a
//!       `json_schema`, and a tool call free and `strict`, each alone and
//!       beside free chat streams. Prints tokens per second, the held cell's
//!       over its free twin's, the misses the grammar repaired and the drafts
//!       the server made a token beside each, under the drafter the server
//!       reports; one run is one server start. Exit 2 when the requests
//!       beside a held one keep less of their drafts than the floor of what
//!       they keep beside a free one. A model that serves neither held kind:
//!       no figure, exit 3. Exit 1 void. An error detector, not a gate.
//!   `record  --listen <proxy> --target <engine-url> --out <load>-trace.jsonl
//!             [--class <policy>]`
//!       The capture proxy (spec 03): accepts OpenAI chat-completions from a
//!       live agent client, records each request as a trace line, forwards
//!       it to the target engine, and pipes the response back. `POST
//!       /v1/session/end` finalizes the trace and stops the proxy.
//!   `g3      --endpoint <url> --artifact <artifact.ninfer> [--label L]
//!             [--profile P] [--session S] [--corpus <bank.ids>] [--out <record.json>]`
//!       The G3 measurement instrument (P3-07): the C=1 / C=4 /
//!       ITL cells (spec 03) over HTTP/SSE against any OpenAI-compatible
//!       endpoint. Writes one engine's record.
//!   `g3-gate --ours <ignis-record.json> --ref <reference-record.json>
//!             [--note <text>] [--out <verdict.json>]`
//!       The G3 verdict over two such records: C=1/C=4 aggregate throughput
//!       ratio against 99%, ITL p95 ratio against the reference's own p95.
//!       Refuses a verdict when the records are not live/live (different
//!       sessions, a missing cell, a void/bad sample).
//!   `g4      --endpoint <url> --artifact <artifact.ninfer> --trace <trace.jsonl>
//!             [--label L] [--profile P] [--session S] [--conc N] [--corpus <bank.ids>]
//!             [--out <record.json>]`
//!       The G4 measurement instrument (P4-01): replays the
//!       load trace and measures the needle-retrieval cells (64K / 128K).
//!       Writes one *launch* of one engine's record — the trace's SHA-256
//!       and the session id ride along, so `g4-gate` can enforce live/live.
//!   `g4-gate --ours <launch1.json> --ours <launch2.json> [...]
//!             --ref <launch1.json> --ref <launch2.json> [...]
//!             [--note <text>] [--out <verdict.json>]`
//!       The pooled G4 verdict over at least two launches per engine:
//!       the per-class / aggregate pooled throughput ratio
//!       against 99%, and the needle-retrieval floor. Refuses a verdict
//!       when the launches are not live/live (different sessions, different
//!       trace hashes, a missing cell) or fewer than two launches are given
//!       per side.
//!   `g5      --endpoint <url> --artifact <artifact.ninfer> [--label ignis]
//!             [--profile P] [--session S] [--committed-tokens 512]
//!             [--corpus <bank.ids>] [--out <record.json>]
//!             [--depths 24,98,196] [--lanes N]
//!             [--temperature T --top-p P --top-k K [--sample-seed S]]`
//!       The G5 measurement instrument (P5-07): g3's C=1
//!       throughput cell (and its committed-token counter) at three prompt
//!       depths (24K/98K/196K). Writes one *launch* of one engine's record.
//!       `--depths` (K tokens, comma-separated) and `--lanes` (sequences per
//!       depth, each its own prompt) make it a long-context decode cell for
//!       the speculative counters (#578), and the sampling flags are
//!       `replay`'s; the record's `sampling` names what was sent. A depth
//!       other than the three, or lanes other than 1, is a cell `g5-gate`
//!       has no pooled verdict for.
//!   `g5-gate --ours <launch1.json> --ours <launch2.json> [...]
//!             --ref <launch1.json> --ref <launch2.json> [...]
//!             [--note <text>] [--out <verdict.json>]`
//!       The pooled G5 verdict over at least two launches per engine:
//!       one committed-tok/s ratio per depth against 99%,
//!       reusing `g4-gate`'s pooling rule. Refuses a verdict when the
//!       launches are not live/live or fewer than two launches are given
//!       per side.
//!   `g5-equivalence --spec-on <url> --spec-off <url> --artifact <artifact.ninfer>
//!             [--max-tokens 64] [--out <report.json>]`
//!       The phase 5 correctness oracle (P5-07): the canary suite run
//!       greedy against a speculation-on and a speculation-off endpoint (or
//!       the same endpoint restarted between runs), compared token-for-token
//!       for exact equality. Exits non-zero on the first divergence, naming
//!       the canary and the position.
//!   `g5-equivalence capture --endpoint <url> --artifact <artifact.ninfer>
//!             --side spec-on|spec-off --session <id> --out <capture.json>`
//!       One side of that check against the launch live now, kept on disk
//!       with its side and session (#156): two engines do not fit on the card
//!       at once, so the gate captures the spec-off launch, restarts with
//!       speculation on, captures again, and compares with
//!       `--spec-on-capture <on.json> --spec-off-capture <off.json>`.
//!   `round-arms --baseline <ignis-server> --branch <ignis-server> --artifact <artifact.ninfer>
//!             --batch drafts15|drafts7|plain [--legs B,N1,N0,N0,N1,B] [--reps 2] [--cells a,b]
//!             [--out <dir>] [--prompts <prompts.json>] [--port 18778] [--metrics-port 19778]
//!             [--ready-timeout 900] [--stall 300]`
//!       The 27B's decode rounds served, executable against executable
//!       (GitHub #778, `make bench-round-arms`): it starts each leg's server
//!       itself, plays the client, prints the table and flags what looks
//!       wrong; exit 2 on a flag, 1 on a void batch. Run it under the GPU
//!       lock. See `ignis_bench::round_arms`.
//!   `expert-cache --load 16gb|32gb --server <ignis-server> --artifact <artifact.ninfer>
//!             [--corpus <bank.ids> (required for 32gb)] [--out <dir>] [--passes 2] [--off-only]
//!             [--samples 3] [--ttft-cells 8192,65536] [--port 18787] [--metrics-port 19787]
//!             [--ready-timeout 900] [--reload-timeout 900] [--server-arg <word>]...
//!             [--bytes-per-token-max 0.85] [--decode-16gb-min 1.08] [--decode-32gb-min 0.97]
//!             [--itl-p99-max 1.10] [--g3-speed-min 0.97] [--ttft-within-pct 3]`
//!       Flash-Next's expert cache levers off and on (GitHub #787, spec #781,
//!       `make bench-expert-cache`): it launches the load itself once a pass,
//!       switches each arm through `/v1/config` with a reload and reads it
//!       back, runs `small-card` (on 32gb `g3` too) and one greedy capture an
//!       arm, and prints the verdict against #781's thresholds, each a flag;
//!       exit 2 on a flag, 1 on a void run. `--off-only` runs the off arm
//!       alone, on a build with or without the lever fields. Run it under
//!       the GPU lock. An error detector, not a gate. See
//!       `ignis_bench::expert_cache`.
//!   `expert-cache compare --base <expert-cache.json> --new <expert-cache.json> [--decode-within-pct 3]`
//!       Two records' off arms, #781's baseline: pooled decode within 3%
//!       either way, the greedy tokens and the VRAM plan lines identical.
//!   `qwen4 --server <ignis-server> --artifact <artifact.ninfer> [--out <dir>] [--lanes 1,2,4,8]
//!             [--chunks 1024,2048,4096,8192] [--port 18807] [--metrics-port 19807] [--ready-timeout 900]
//!             [--server-arg <word>]... [--spec-gain-min 1.03] [--spec-keep-min 0.97] [--lanes-gain-min 1.05]
//!             [--chunk-slower-max 1.10] [--decode-16gb-min 20] [--context-16gb-min 65536] [--host-ram-gib-max 24]`
//!       Qwen4-35B-A3B measured (GitHub #807, `make bench-qwen4`): it launches
//!       each load itself, prints one table, the `rtx5090` profile's defaults
//!       that follow from it, and whether a simulated 16 GB card can use the
//!       model; exit 2 when it cannot, 1 when something was not measured. It
//!       refuses to start while a process computes on the card. Run it under
//!       the GPU lock. See `ignis_bench::qwen4`.
//!   `qwen4 --from <qwen4.json> [the thresholds]`
//!       The same table and defaults from a saved record, without the card.
//!   `qwen4-compare --baseline <ignis-server> [--candidate <ignis-server>] --artifact <artifact.ninfer> [--out <dir>]
//!             [--drafting off,mtp,dflash2[:rows=<n>][:drafts=<n>]] [--starts 2] [--at-once 4[,8...]] [--16gb|--12gb] [--smoke]
//!             [--agent-trace <trace.jsonl>] [--agent-requests 6] [--reply-tokens 512] [--long-tokens 8192]
//!             [--longest-tokens 65536] [--samples 3] [--no-kernels] [--nsys <nsys>] [--port 18811]
//!             [--metrics-port 19811] [--ready-timeout 900] [--baseline-arg <word>]... [--candidate-arg <word>]...
//!             [--baseline-env IGNIS_<KEY>=<value>]... [--candidate-env IGNIS_<KEY>=<value>]... [--exact-only]
//!             [--baseline-artifact <artifact>] [--candidate-artifact <artifact>] [--read-tokens 16384,65536]
//!             [--solo-widths 2048,4096,8192] [--prompts bank|synthetic] [--keep-capture]`
//!       Two builds of the server compared on Qwen4-35B-A3B (GitHub #811,
//!       `make bench-qwen4-compare`): each build started `--starts` times for
//!       each way of drafting, in mirrored order, one table of which writes
//!       faster and answers sooner, and the time budget of the whole chain;
//!       exit 1 when the run is void or something was not measured. Run it
//!       under the GPU lock. See `ignis_bench::qwen4_compare`. A
//!       `--baseline-arg` or `--candidate-arg` word (GitHub #880) is added to
//!       that build's command line after the run's own flags, and its tables
//!       name the build with them: one build against itself with a setting
//!       on and off (`--candidate-arg --model-prefill-dense-activations
//!       --candidate-arg fp8`). A `--baseline-env` or `--candidate-env`
//!       variable (GitHub #854), `IGNIS_` only, is given to that build's
//!       server, its start under the profiler too, and names the build the
//!       same way (`--baseline-env IGNIS_FN_FIXED_SLOTS=0`). The last build runs a second way too (GitHub
//!       #886), with `--speed-options on` after its own words, as
//!       `<name>-speed-options`: its own column, held against the build it is
//!       of; `--exact-only` runs each build exact alone. A build loads its own
//!       `--baseline-artifact` or `--candidate-artifact` where one is named,
//!       else `--artifact` (GitHub #850: two files of one model, one server),
//!       and the tables then name each build's; they also say the room each
//!       load planned for conversations, its KV pool, off its plan line, and
//!       the host RAM it pinned off its host plan line (GitHub #863). A
//!       short request sent while a lane reads a prompt of `--longest-tokens`
//!       is timed too, its first token and its longest wait (GitHub #832).
//!       GitHub #929: `--16gb` runs a 16 GB card's plan, the RTX 5060 Ti 16
//!       GB's budget less its CUDA context plus this host's (a load that
//!       measured another context starts again on it, once), on the
//!       `rtx-16gb` profile at 262,144 tokens and 4 lanes; the start under the
//!       profiler reads each of `--read-tokens` (16,384 and 65,536) alone,
//!       cold, and the tables give that read stage by stage, projected onto
//!       the RTX 5060 Ti 16 GB; `--solo-widths` starts each build at each
//!       solo width, a build of its own. GitHub #936: `--12gb` runs a 12 GB
//!       card's plan the same way, the RTX 5070's budget on the `rtx-12gb`
//!       profile at 262,144 tokens, 4 lanes and its 4,096-token chunk, which
//!       both builds' solo width is pinned to as `--16gb` pins 2,048; a build
//!       runs its own solo width with `--candidate-arg
//!       --model-prefill-chunk-solo --candidate-arg auto`. GitHub #947: the
//!       long prompts are windows of the text bank, ignis's own source and
//!       docs at one commit (`ignis_bench::bank`), cut once a run, and
//!       `--prompts synthetic` takes the filler generator's instead; the
//!       tables give the expert bytes each read moved per prompt token, the
//!       recorded agent requests' beside them. GitHub #951: and how each
//!       server ran the prompt chunks it read, graphed or eagerly, with the
//!       graphs' host time; `--keep-capture` keeps each start under the
//!       profiler's capture beside its log instead of deleting it.
//!   `qwen4-compare --from <qwen4-compare.json>`
//!       The same tables from a saved record, without the card.
//!   `step-parts --trace <capture_cuda_gpu_trace.csv> --tokens <n> [--skip <rounds>]`
//!       The expert residency's step in its parts (GitHub #854), off a
//!       profiler's trace of a server writing (`nsys profile --trace=cuda
//!       --cuda-graph-trace=node`, then `nsys stats -r cuda_gpu_trace -f
//!       csv`): each part's device time a token of the `--tokens` its decode
//!       rounds wrote, the first `--skip` rounds (a warm-up's) left out. See
//!       `ignis_bench::step_parts`.
//!   `decisions --endpoint <url> [--label <run>] [--sets authored,entailment,twins,pointing,locate]
//!             [--undetermined off,hidden,answer] [--efforts none,medium] [--orders declared|both]
//!             [--share-line 0.5] [--box-iou 0.5] [--fixtures <dir>] [--temperatures 1,1.5,2]
//!             [--against <earlier decisions.json>] [--move-line 0.5] [--from <decisions.json>] [--out <decisions.json>]`
//!       The decisions' scenario (GitHub #999, spec #997) against a running
//!       server: the authored decisions, the entailment set and the twin set
//!       through `/v1/decide` (and, GitHub #1021, pointing scenes at four
//!       sizes and `locate` questions, each asked once, with a table of the
//!       method that answered, the heads' hits beside the chain's, `found` on
//!       the absent questions and each refusal's code), one question a request, under each value of
//!       `undetermined` and each `reasoning_effort` named, read and at
//!       `medium` unless told otherwise. Prints how many are
//!       right, how the undetermined share separates the twins, how often an
//!       answer at each level of confidence is right, a decision's time, and
//!       with `--orders both` how much a `choice`'s option order weighs. What
//!       the server refuses as not served reads "not served". `--temperatures`
//!       reads the readouts again at each, `--against` how far each answer
//!       moved from an earlier run's, `--from` a saved run again with no
//!       server (GitHub #991). Exit 1 void, 3
//!       the model serves no decision. See `ignis_bench::decisions`.
//!
//! `replay`/`canary` drive a live endpoint through the real `HttpEndpoint`
//! (the `ignis-server`'s OpenAI-compatible API); `report`/`gate` are fully
//! functional on their own (they compare recorded runs and canary results);
//! `record` captures a live session (the gate-run's capture piece, spec 03).
//!
//! `ttft`, `g3`, `g4` and `g5` each write one engine's record, and `g2`,
//! `g3-gate`, `g4-gate` and `g5-gate` compare two engines' records by the
//! measuring rule the library's opening documentation states: one session,
//! cold prefixes, at least two independent launches a side. The thresholds
//! they print are those of the phase gates and decide no gate (ADR 0082).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use ignis_bench::{
    canary::{self, CanaryResult},
    client::{is_recorded_chat_body, replay, Endpoint, HttpEndpoint, ReplayConfig, RetryPolicy, MAX_RETRY_WAIT},
    equivalence,
    g2, g3, g3_gate, g4, g4_gate, g5, g5_gate,
    gate::GateReport,
    metrics::Run,
    sampling::Sampling,
    oracle::{self, Fixture},
    record::{ClassPolicy, RecordConfig, RecordServer},
    report::PerformanceReport,
    time::new_session_id,
    trace::Trace,
    small_card,
    ttft::{self, CellSpec, ImageCellSpec, TtftConfig},
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("replay") => cmd_replay(&args[1..]),
        Some("canary") => cmd_canary(&args[1..]),
        Some("report") => cmd_report(&args[1..]),
        Some("gate") => cmd_gate(&args[1..]),
        Some("record") => cmd_record(&args[1..]),
        Some("oracle") => cmd_oracle(&args[1..]),
        Some("ttft") => cmd_ttft(&args[1..]),
        Some("ttft-pool") => cmd_ttft_pool(&args[1..]),
        Some("small-card") => cmd_small_card(&args[1..]),
        Some("round-arms") => cmd_round_arms(&args[1..]),
        Some("overtake") => cmd_overtake(&args[1..]),
        Some("structured") => cmd_structured(&args[1..]),
        Some("expert-cache") => cmd_expert_cache(&args[1..]),
        Some("qwen4") => cmd_qwen4(&args[1..]),
        Some("qwen4-compare") => cmd_qwen4_compare(&args[1..]),
        Some("step-parts") => cmd_step_parts(&args[1..]),
        Some("decisions") => cmd_decisions(&args[1..]),
        Some("g2") => cmd_g2(&args[1..]),
        Some("g3") => cmd_g3(&args[1..]),
        Some("g3-gate") => cmd_g3_gate(&args[1..]),
        Some("g4") => cmd_g4(&args[1..]),
        Some("g4-gate") => cmd_g4_gate(&args[1..]),
        Some("g5") => cmd_g5(&args[1..]),
        Some("g5-gate") => cmd_g5_gate(&args[1..]),
        Some("g5-equivalence") => cmd_g5_equivalence(&args[1..]),
        _ => {
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    eprintln!("{}", usage());
}

/// The usage text: a line for every subcommand, its name, then its flags.
fn usage() -> String {
    format!(
        "usage:
  ignis-bench replay --trace <trace.jsonl> --endpoint <url> [--conc N] [--scale F] [--out <run.json>] [--label L]
                     [--as-recorded] [--retry-engine-full [--retry-max N] [--retry-max-wait S] [--retry-total-wait S]]
                     [--temperature T --top-p P --top-k K [--sample-seed S]]
  ignis-bench canary --endpoint <url> [--out <canary.json>]
  ignis-bench report --ours <ours.json> --ref <ref.json>
  ignis-bench gate --ours <ours.json> --ref <ref.json> --canary <canary.json> [--out <gate.json>]
  ignis-bench record --listen <proxy> --target <engine-url> --out <load>-trace.jsonl [--class <policy>]
  ignis-bench oracle record --endpoint <url> --artifact <artifact.ninfer> --out <fixture.json> [--max-tokens N]
  ignis-bench oracle compare --fixture <fixture.json> --endpoint <url> --artifact <artifact.ninfer> [--first-n N]
  ignis-bench oracle compare --fixture <fixture.json> --candidate <candidate-fixture.json> [--first-n N]
  ignis-bench ttft --endpoint <url> --artifact <artifact.ninfer> --cells 8192,32768 [--samples 5] [--max-tokens 8]
                   [--image <screenshot.png> [--image-question <text>]]
                   [--label ignis] [--profile <text>] [--session <id>] [--corpus <bank.ids>] [--out <record.json>]
  ignis-bench ttft-pool --launch <launch1.json> --launch <launch2.json> [--launch ...] --out <pooled.json>
  ignis-bench small-card --endpoint <url> [--metrics <url>|off] [--cells 8192,65536] [--samples 3]
                         [--decode-tokens 256] [--out <small-card.json>]
  ignis-bench round-arms --baseline <ignis-server> --branch <ignis-server> --artifact <artifact.ninfer>
                         --batch drafts15|drafts7|plain [--legs B,N1,N0,N0,N1,B] [--reps 2] [--cells a,b]
                         [--out <dir>] [--prompts <prompts.json>] [--port 18778] [--metrics-port 19778]
                         [--ready-timeout 900] [--stall 300]
  ignis-bench expert-cache --load 16gb|32gb --server <ignis-server> --artifact <artifact.ninfer>
                           [--corpus <bank.ids> (required for 32gb)] [--out <dir>] [--passes 2] [--off-only]
                           [--samples 3] [--ttft-cells 8192,65536] [--port 18787] [--metrics-port 19787]
                           [--ready-timeout 900] [--reload-timeout 900] [--server-arg <word>]...
                           [--bytes-per-token-max 0.85] [--decode-16gb-min 1.08] [--decode-32gb-min 0.97]
                           [--itl-p99-max 1.10] [--g3-speed-min 0.97] [--ttft-within-pct 3]
  ignis-bench expert-cache compare --base <expert-cache.json> --new <expert-cache.json> [--decode-within-pct 3]
  ignis-bench qwen4 --server <ignis-server> --artifact <artifact.ninfer> [--out <dir>] [--lanes 1,2,4,8]
                    [--chunks 1024,2048,4096,8192] [--port 18807] [--metrics-port 19807] [--ready-timeout 900]
                    [--server-arg <word>]... [--spec-gain-min 1.03] [--spec-keep-min 0.97] [--lanes-gain-min 1.05]
                    [--chunk-slower-max 1.10] [--decode-16gb-min 20] [--context-16gb-min 65536] [--host-ram-gib-max 24]
  ignis-bench qwen4 --from <qwen4.json> [the thresholds]
  ignis-bench qwen4-compare --baseline <ignis-server> [--candidate <ignis-server>] --artifact <artifact.ninfer>
                            [--out <dir>] [--drafting off,mtp,dflash2[:rows=<n>][:drafts=<n>]] [--starts 2] [--at-once 4[,8...]] [--16gb|--12gb] [--smoke]
                            [--agent-trace <trace.jsonl>] [--agent-requests 6] [--reply-tokens 512] [--long-tokens 8192]
                            [--longest-tokens 65536] [--samples 3] [--no-kernels] [--nsys <nsys>] [--port 18811]
                            [--metrics-port 19811] [--ready-timeout 900] [--baseline-arg <word>]... [--candidate-arg <word>]...
                            [--baseline-env IGNIS_<KEY>=<value>]... [--candidate-env IGNIS_<KEY>=<value>]... [--exact-only]
                            [--baseline-artifact <artifact>] [--candidate-artifact <artifact>] [--read-tokens 16384,65536]
                            [--solo-widths 2048,4096,8192] [--prompts bank|synthetic] [--keep-capture]
  ignis-bench qwen4-compare --from <qwen4-compare.json>
  ignis-bench step-parts --trace <capture_cuda_gpu_trace.csv> --tokens <n> [--skip <rounds>]
  ignis-bench decisions --endpoint <url> [--label <run>] [--sets authored,entailment,twins,pointing,locate]
                        [--undetermined off,hidden,answer] [--efforts none,medium] [--orders declared|both]
                        [--share-line 0.5] [--box-iou 0.5] [--fixtures <dir>] [--temperatures 1,1.5,2]
                        [--against <earlier decisions.json>] [--move-line 0.5] [--from <decisions.json>] [--out <decisions.json>]
  ignis-bench overtake --endpoint <url> [--share <1..99>] [--long-tokens 120000] [--entry-gap 3] [--margin 10]
                       [--improve 5] [--reload-timeout 900] [--image <picture.png>] [--out <overtake.json>]
                       [--retry-max 100] [--retry-max-wait 30] [--retry-total-wait 300]
  ignis-bench structured --endpoint <url> [--label <run>] [--repeats 3] [--neighbours 3] [--neighbour-tokens 256]
                         [--answer-tokens 512] [--entry-gap 1.5] [--metrics <url>|off] [--drafts-kept-floor 0.5]
                         [--out <structured.json>] [--retry-max 100] [--retry-max-wait 30] [--retry-total-wait 300]
  ignis-bench g2 --ours <ignis-record.json> --ref <reference-record.json> [--note <text>] [--out <verdict.json>]
  ignis-bench g3 --endpoint <url> --artifact <artifact.ninfer> [--label ignis] [--profile <text>]
                 [--session <id>] [--corpus <bank.ids>] [--out <record.json>]
  ignis-bench g3-gate --ours <ignis-record.json> --ref <reference-record.json> [--note <text>] [--out <verdict.json>]
  ignis-bench g4 --endpoint <url> --artifact <artifact.ninfer> --trace <trace.jsonl> [--label ignis]
                 [--profile <text>] [--session <id>] [--conc N] [--corpus <bank.ids>] [--out <record.json>]
  ignis-bench g4-gate --ours <launch.json> [--ours <launch2.json> ...] --ref <launch.json> [--ref <launch2.json> ...]
                      [--note <text>] [--out <verdict.json>]
  ignis-bench g5 --endpoint <url> --artifact <artifact.ninfer> [--label ignis] [--profile <text>]
                 [--depths 24,98,196] [--lanes N] [--temperature T --top-p P --top-k K [--sample-seed S]]
                 [--session <id>] [--committed-tokens 512] [--corpus <bank.ids>] [--out <record.json>]
  ignis-bench g5-gate --ours <launch.json> [--ours <launch2.json> ...] --ref <launch.json> [--ref <launch2.json> ...]
                      [--note <text>] [--out <verdict.json>]
  ignis-bench g5-equivalence (--spec-on <url> | --spec-on-capture <capture.json>)
                      (--spec-off <url> | --spec-off-capture <capture.json>)
                      [--artifact <artifact.ninfer> (required for a live side)] [--session <id>]
                      [--max-tokens 64] [--out <report.json>]
  ignis-bench g5-equivalence capture --endpoint <url> --artifact <artifact.ninfer>
                      --side spec-on|spec-off --session <id> --out <capture.json> [--max-tokens 64]
    two launches, one card: capture --side spec-off, restart with speculation on,
    capture --side spec-on, then --spec-on-capture <on.json> --spec-off-capture <off.json>

environment:
  {timeout_env}=<seconds>   the per-request deadline every subcommand drives an engine with
                            (default {timeout_default} s; 0 removes it). A measurement request
                            that outlives it is reported as the client's own timeout, not as an
                            engine failure.",
        timeout_env = ignis_bench::client::REQUEST_TIMEOUT_ENV,
        timeout_default = ignis_bench::client::DEFAULT_REQUEST_TIMEOUT.as_secs(),
    )
}

/// Return the value following the `--key` flag in an argument list, or
/// `None` (the flag is absent, or it has no value). Flags are spelled
/// `--key` in argv (e.g. `--ours <path>`), so the `key` argument is the
/// flag name *without* the `--` prefix.
fn opt(args: &[String], key: &str) -> Option<String> {
    let flag = format!("--{key}");
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        i += 1;
    }
    None
}

fn require(args: &[String], key: &str) -> Result<String, String> {
    opt(args, key).ok_or_else(|| format!("--{key} is required"))
}

/// Build the endpoint for a subcommand and **say what deadline it drives
/// with** (GitHub #138).
///
/// The deadline that made the G4 needle cell unmeasurable was invisible:
/// nothing configured it, nothing printed it, and nothing in the run record
/// named it, so four launches across two engines read its symptom as an
/// engine fault. A run that prints the number it is using cannot cost
/// anyone that again.
fn endpoint_for(base_url: &str) -> HttpEndpoint {
    let ep = HttpEndpoint::new(base_url);
    match ep.request_timeout() {
        Some(deadline) => eprintln!(
            "request deadline: {} s per request ({}=0 removes it)",
            deadline.as_secs(),
            ignis_bench::client::REQUEST_TIMEOUT_ENV
        ),
        None => eprintln!("request deadline: none (waiting as long as the engine takes)"),
    }
    ep
}

/// The sampling the command line asked for (`--temperature`, `--top-p`,
/// `--top-k`, `--sample-seed`), `None` for the greedy contract.
fn sampling_options(args: &[String]) -> Result<Option<Sampling>, String> {
    let (t, p, k, s) = (opt(args, "temperature"), opt(args, "top-p"), opt(args, "top-k"), opt(args, "sample-seed"));
    Sampling::from_flags(t.as_deref(), p.as_deref(), k.as_deref(), s.as_deref())
}

/// [`sampling_options`] for a command that sends them (`replay`, `g5`): what
/// it will send said on stderr, a greedy run saying nothing, and a refused
/// flag said and returned as the command's exit.
fn sampling_or_exit(args: &[String]) -> Result<Option<Sampling>, ExitCode> {
    let sampling = sampling_options(args).map_err(|e| {
        eprintln!("error: {e}");
        ExitCode::FAILURE
    })?;
    if let Some(sampling) = &sampling {
        eprintln!("{}", sampling.describe());
    }
    Ok(sampling)
}

/// `g5`'s cell (GitHub #578): the depths it measures, in order (`--depths`,
/// K tokens, comma-separated; the gate's [`g5::DEPTHS`] unset), and the
/// sequences fired at once per depth (`--lanes`, from 1; 1 unset).
fn g5_cell_options(args: &[String]) -> Result<(Vec<u32>, usize), String> {
    let depths = match opt(args, "depths") {
        None => g5::DEPTHS.to_vec(),
        Some(list) => list
            .split(',')
            .map(|k| k.trim().parse::<u32>().ok().filter(|k| *k >= 1).and_then(|k| k.checked_mul(1024)))
            .collect::<Option<Vec<u32>>>()
            .ok_or_else(|| format!("--depths {list}: a comma-separated list of depths in K tokens (e.g. 24,98,196)"))?,
    };
    let lanes = match opt(args, "lanes") {
        None => 1,
        Some(v) => v.parse::<usize>().ok().filter(|n| *n >= 1).ok_or_else(|| format!("--lanes {v}: not a whole number from 1"))?,
    };
    Ok((depths, lanes))
}

/// `replay`'s opt-in fidelity options: `--as-recorded`, and
/// `--retry-engine-full` with its `--retry-max` / `--retry-max-wait` /
/// `--retry-total-wait` bounds ([`retry_bounds`]). A bound without the
/// switch it tunes is refused rather than ignored.
fn replay_options(args: &[String]) -> Result<(bool, Option<RetryPolicy>), String> {
    let as_recorded = args.iter().any(|a| a == "--as-recorded");
    if !args.iter().any(|a| a == "--retry-engine-full") {
        if ["retry-max", "retry-max-wait", "retry-total-wait"].iter().any(|key| opt(args, key).is_some()) {
            return Err("--retry-max, --retry-max-wait and --retry-total-wait need --retry-engine-full".into());
        }
        return Ok((as_recorded, None));
    }
    Ok((as_recorded, Some(retry_bounds(args, RetryPolicy::default())?)))
}

/// The `engine_full` retry's `--retry-max` / `--retry-max-wait` /
/// `--retry-total-wait` over `defaults`: a count that is not a whole number,
/// a wait that is not a sane number of seconds, or a `--retry-max-wait` past
/// the server's 60 s, is refused.
fn retry_bounds(args: &[String], defaults: RetryPolicy) -> Result<RetryPolicy, String> {
    let max_retries = match opt(args, "retry-max") {
        Some(v) => v.parse::<u32>().map_err(|_| format!("--retry-max {v}: not a whole number"))?,
        None => defaults.max_retries,
    };
    let seconds = |flag: &str, v: &str| {
        v.parse::<f64>()
            .ok()
            .and_then(|s| std::time::Duration::try_from_secs_f64(s).ok())
            .ok_or_else(|| format!("--{flag} {v}: not a number of seconds"))
    };
    let max_wait = match opt(args, "retry-max-wait") {
        Some(v) => {
            let wait = seconds("retry-max-wait", &v)?;
            if wait > MAX_RETRY_WAIT {
                return Err(format!(
                    "--retry-max-wait {v}: the server's Retry-After is 1 to 60 seconds, so a longer cap waits for nothing"
                ));
            }
            wait
        }
        None => defaults.max_wait,
    };
    let total_wait = match opt(args, "retry-total-wait") {
        Some(v) => seconds("retry-total-wait", &v)?,
        None => defaults.total_wait,
    };
    Ok(RetryPolicy { max_retries, max_wait, total_wait })
}

fn cmd_replay(args: &[String]) -> ExitCode {
    let trace_path = match require(args, "trace") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let endpoint = opt(args, "endpoint").unwrap_or_else(|| "http://127.0.0.1:8080".into());
    let conc = opt(args, "conc").and_then(|v| v.parse::<usize>().ok()).unwrap_or(8);
    let scale = opt(args, "scale").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0);
    let label = opt(args, "label").unwrap_or_else(|| "ignis".into());
    let out = opt(args, "out");

    let trace = match Trace::from_path(Path::new(&trace_path)) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let (as_recorded, retry) = match replay_options(args) {
        Ok(options) => options,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let sampling = match sampling_or_exit(args) {
        Ok(sampling) => sampling,
        Err(code) => return code,
    };
    let mut ep = endpoint_for(&endpoint).as_recorded(as_recorded).with_sampling(sampling);
    if let Some(policy) = retry {
        ep = ep.with_retry(policy);
    }
    if as_recorded {
        let recorded = trace.lines().iter().filter(|l| is_recorded_chat_body(&l.prompt)).count();
        eprintln!(
            "as recorded: {recorded} of {} lines sent as recorded (a line holding a chat request body is sent as that body, any other as one flat message)",
            trace.len()
        );
    }
    if let Some(policy) = retry {
        eprintln!(
            "engine_full: waited out and resent (up to {} times, each wait at most {} s, {} s of waiting in all)",
            policy.max_retries,
            policy.max_wait.as_secs_f64(),
            policy.total_wait.as_secs_f64()
        );
    }
    // Pre-flight: the engine must be reachable and have a model loaded — a
    // clean error beats N failed requests in the run file.
    match ep.list_models() {
        Ok(models) => eprintln!("engine {endpoint}: {}", models.join(", ")),
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let ep: Arc<dyn Endpoint> = Arc::new(ep);
    let cfg = ReplayConfig {
        max_concurrency: conc,
        time_scale: scale,
    };
    let metrics = replay(ep, &trace, &cfg);
    let run = Run::new(label, metrics).with_sampling(sampling);
    let json = serde_json::to_string_pretty(&run).expect("serialize run");

    match out {
        Some(path) => match std::fs::write(&path, &json) {
            Ok(()) => eprintln!("wrote {path}"),
            Err(e) => {
                eprintln!("error: write {path}: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => println!("{json}"),
    }
    ExitCode::SUCCESS
}

fn cmd_canary(args: &[String]) -> ExitCode {
    let endpoint = match require(args, "endpoint") {
        Ok(u) => u,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let out = opt(args, "out");
    let ep = endpoint_for(&endpoint);
    // Pre-flight: the engine must be reachable and have a model loaded — a
    // clean error beats a full canary run that fails on every request.
    match ep.list_models() {
        Ok(models) => eprintln!("engine {endpoint}: {}", models.join(", ")),
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let ep: Arc<dyn Endpoint> = Arc::new(ep);
    let results = canary::run_canaries(&*ep);
    let consistent = canary::suite_consistent(&results);
    for r in &results {
        println!(
            "canary {:<12} sane={} deterministic={} answer={}{}",
            r.id,
            r.sane,
            r.deterministic,
            // GitHub #144: an empty answer because the turn was still
            // thinking is a budget fact, and the report says so rather than
            // leaving it to be inferred from an empty field.
            if r.thinking_only() {
                "thinking-only"
            } else {
                "reached"
            },
            if r.consistent() { "" } else { "  <-- DIVERGENT" },
        );
        // An unsane canary carries the sanity reason (the divergence report
        // must say *why*, not just *what*).
        if let Some(reason) = &r.sane_reason {
            println!("             why: {reason}");
        }
    }
    println!("self-consistency: {}", if consistent { "PASS" } else { "FAIL" });
    // Ship the divergence report as JSON (`--out`, spec 02 / ADR 0007).
    if let Some(path) = out {
        let json = serde_json::to_string_pretty(&results).expect("serialize canary results");
        match std::fs::write(&path, &json) {
            Ok(()) => eprintln!("wrote {path}"),
            Err(e) => {
                eprintln!("error: write {path}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if consistent {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_report(args: &[String]) -> ExitCode {
    let ours_path = match require(args, "ours") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let ref_path = match require(args, "ref") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let ours = match load_run(&ours_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let reference = match load_run(&ref_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let report = PerformanceReport::new(&ours, &reference);
    print!("{}{}{}", report.render(), ours.queueing_note(), reference.queueing_note());
    if report.gate_passed() {
        ExitCode::SUCCESS
    } else {
        eprintln!("below the detector's threshold (>= {}% of reference speed; no gate, ADR 0082)", report.threshold * 100.0);
        ExitCode::FAILURE
    }
}

fn cmd_gate(args: &[String]) -> ExitCode {
    let ours_path = match require(args, "ours") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let ref_path = match require(args, "ref") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let canary_path = match require(args, "canary") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let out = opt(args, "out");

    let ours = match load_run(&ours_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let reference = match load_run(&ref_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    // The canary (divergence) results (`canary --out`): the
    // self-consistency half of the v1 verdict (ADR 0007). The v1 verdict is
    // the *conjunction* of the performance threshold and the self-consistency
    // check (spec 02), so the canary file is required; the performance-
    // only comparison lives in `report`.
    let canary = match load_canaries(&canary_path) {
        Ok(results) => results,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // The v1 acceptance artifact (ADR 0007's correctness check, no gate
    // since ADR 0082): the performance report (the 99% threshold, per class) + the divergence report (canary
    // self-consistency), a single overall verdict.
    let artifact = GateReport::new(PerformanceReport::new(&ours, &reference), canary);
    print!("{}{}{}", artifact.render(), ours.queueing_note(), reference.queueing_note());

    // Ship the artifact as JSON (`--out`, spec 02).
    if let Some(path) = out {
        let json =
            serde_json::to_string_pretty(&artifact).expect("serialize the gate artifact");
        match std::fs::write(&path, &json) {
            Ok(()) => eprintln!("wrote {path}"),
            Err(e) => {
                eprintln!("error: write {path}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    if artifact.passed() {
        ExitCode::SUCCESS
    } else {
        // Which half of the v1 verdict failed (report both when both
        // failed — a bare "the gate failed" would hide one of the two).
        let perf = artifact.performance.gate_passed();
        let consistent = canary::suite_consistent(&artifact.canary);
        let detail = match (perf, consistent) {
            (false, false) => {
                "ours is below the 99% performance threshold AND the self-consistency check failed (a canary diverged)"
            }
            (false, true) => "ours is below the 99% performance threshold",
            (true, false) => "the self-consistency check failed (a canary diverged)",
            (true, true) => unreachable!("gate_passed() && consistent but passed() is false"),
        };
        eprintln!("v1 verdict FAIL (no gate, ADR 0082): {detail}");
        ExitCode::FAILURE
    }
}

fn cmd_record(args: &[String]) -> ExitCode {
    let listen = match require(args, "listen") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let target = match require(args, "target") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let out = match require(args, "out") {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let class = opt(args, "class").unwrap_or_else(|| "first-is-main".into());
    let policy = match ClassPolicy::parse(&class) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    // Pre-flight: the target engine must be reachable and have a model
    // loaded — a clean error beats a proxy that 502s on every request.
    let probe = endpoint_for(&target);
    match probe.list_models() {
        Ok(models) => eprintln!("target {target}: {}", models.join(", ")),
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    let out_display = out.clone();
    let server = match RecordServer::new(RecordConfig {
        listen,
        target,
        out: PathBuf::from(&out),
        class_policy: policy,
    }) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let rt = match tokio::runtime::Runtime::new() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let result = rt.block_on(async move {
        let (url, listener) = server.bind().await?;
        eprintln!(
            "ignis-bench record: capturing on {url} (target {})",
            server.target()
        );
        eprintln!("  agent client -> {url}/v1/chat/completions (OpenAI chat-completions)");
        eprintln!("  session end  -> POST {url}/v1/session/end (or Ctrl-C — the trace is already complete: lines are flushed on arrival)");
        eprintln!("  trace -> {out_display}");
        let summary = server.serve(listener).await?;
        eprintln!(
            "recorded {} requests ({} main, {} sub) over {} ms -> {}",
            summary.requests,
            summary.main,
            summary.sub,
            summary.duration_ms,
            summary
                .file
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(no requests)".into()),
        );
        Ok::<(), String>(())
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Every value following a repeated `--key` flag (e.g. `--note`), in argv
/// order. [`opt`] takes only the first; the G2 verdict may carry several
/// known inequalities.
fn repeated_opt(args: &[String], key: &str) -> Vec<String> {
    let flag = format!("--{key}");
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .collect()
}

/// `ttft` (P2-05, GitHub #87): measure time to first token at one or more
/// exact prompt lengths, on cold prefixes, against one OpenAI-compatible
/// endpoint. The record it writes is one half of a G2 verdict; `g2`
/// compares two of them.
fn cmd_ttft(args: &[String]) -> ExitCode {
    // GitHub #181: a record may carry only the multimodal cell.
    let image_path = opt(args, "image").map(PathBuf::from);
    let cells_required = if image_path.is_some() {
        Ok(opt(args, "cells").unwrap_or_default())
    } else {
        require(args, "cells")
    };
    let (endpoint, artifact, cells_raw) = match (
        require(args, "endpoint"),
        require(args, "artifact"),
        cells_required,
    ) {
        (Ok(e), Ok(a), Ok(c)) => (e, a, c),
        (e, a, c) => {
            for err in [e.err(), a.err(), c.err()].into_iter().flatten() {
                eprintln!("{err}");
            }
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let samples = opt(args, "samples")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(ttft::DEFAULT_SAMPLES);
    let max_tokens = opt(args, "max-tokens")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(ttft::DEFAULT_MAX_TOKENS);
    let label = opt(args, "label").unwrap_or_else(|| "ignis".into());
    let profile = opt(args, "profile").unwrap_or_else(|| "unrecorded".into());
    // One session: the *same* session id must be passed to both
    // engines' runs, so a generated one is announced loudly enough to be
    // reused by the second run.
    let session = opt(args, "session").unwrap_or_else(new_session_id);
    let out = opt(args, "out");
    let corpus = opt(args, "corpus").map(PathBuf::from);
    if let Some(path) = &corpus {
        // Fail before any request is sent: a missing corpus file would
        // otherwise fail every cell (and the gate) with a late error.
        if !path.is_file() {
            eprintln!("error: --corpus file not found: {path:?}");
            return ExitCode::FAILURE;
        }
        eprintln!("corpus mode: prompts are cut from {path:?} (detokenized windows, no filler growth)");
    }

    let mut specs = Vec::new();
    for raw in cells_raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match raw.parse::<u32>() {
            Ok(prompt_tokens) => specs.push(CellSpec { prompt_tokens, samples }),
            Err(_) => {
                eprintln!("error: --cells expects comma-separated token counts, got `{raw}`");
                return ExitCode::FAILURE;
            }
        }
    }
    if specs.is_empty() && image_path.is_none() {
        eprintln!("error: --cells named no cells");
        return ExitCode::FAILURE;
    }
    let image = match &image_path {
        None => None,
        Some(path) => match std::fs::read(path) {
            Ok(png) => Some(ImageCellSpec {
                png,
                question: opt(args, "image-question").unwrap_or_else(|| ttft::DEFAULT_IMAGE_QUESTION.into()),
                samples,
            }),
            Err(e) => {
                eprintln!("error: --image {path:?}: {e}");
                return ExitCode::FAILURE;
            }
        },
    };

    // The artifact's own tokenizer + chat template: what makes a cell's
    // claimed prompt length the length the engine actually prefills.
    let frontend = match open_frontend(&artifact) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ep = endpoint_for(&endpoint);
    let engine = match ep.list_models() {
        Ok(models) if !models.is_empty() => {
            eprintln!("engine {endpoint}: {}", models.join(", "));
            models[0].clone()
        }
        Ok(_) => {
            eprintln!("error: engine {endpoint} reports no loaded model");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "ttft session {session}: {} cells x {samples} samples (+1 warmup) against {label}",
        specs.len() + usize::from(image.is_some())
    );

    let cfg = TtftConfig {
        cells: specs,
        max_tokens,
        label,
        profile,
        artifact,
        session,
        corpus,
        image,
    };
    let record = ttft::measure(&ep, &frontend, engine, endpoint, &cfg);
    print!("{}", record.render());

    if let Some(path) = &out {
        if let Err(e) = record.write(Path::new(path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    // A cell whose samples were not all cold measured something other than
    // prefill; the gate check would refuse it anyway, so say so here.
    let contaminated: Vec<u32> = record
        .cells
        .iter()
        .filter(|c| !c.all_cold())
        .map(|c| c.prompt_tokens)
        .collect();
    if contaminated.is_empty() {
        eprintln!("all samples cold; pass --session {} to the other engine's run", cfg.session);
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "error: cells {contaminated:?} did not produce a full set of cold samples — this \
             record cannot decide the gate"
        );
        ExitCode::FAILURE
    }
}

/// `small-card` (#340, spec 27b-16gb/05 Part B): the one-command record a
/// 16 GB card's owner pastes into an issue. Prints the JSON on stdout (the
/// progress goes to stderr), and writes it to `--out` too when given.
fn cmd_small_card(args: &[String]) -> ExitCode {
    let endpoint = match require(args, "endpoint") {
        Ok(e) => e,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let metrics = match opt(args, "metrics").as_deref() {
        Some("off") => small_card::MetricsAt::Off,
        Some(url) => small_card::MetricsAt::Url(url.to_string()),
        None => small_card::MetricsAt::Server,
    };
    let mut cells = Vec::new();
    match opt(args, "cells") {
        None => cells.extend(small_card::DEFAULT_CELLS),
        Some(raw) => {
            for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                match part.parse::<u32>() {
                    Ok(n) => cells.push(n),
                    Err(_) => {
                        eprintln!("error: --cells expects comma-separated token counts, got `{part}`");
                        return ExitCode::FAILURE;
                    }
                }
            }
        }
    }
    let whole = |key: &str, default: usize| -> Result<usize, String> {
        match opt(args, key) {
            None => Ok(default),
            Some(v) => v.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| format!("--{key} {v}: not a positive whole number")),
        }
    };
    let (samples, decode_tokens) = match (whole("samples", small_card::DEFAULT_SAMPLES), whole("decode-tokens", small_card::DEFAULT_DECODE_TOKENS as usize)) {
        (Ok(s), Ok(d)) => (s, d as u32),
        (s, d) => {
            for err in [s.err(), d.err()].into_iter().flatten() {
                eprintln!("error: {err}");
            }
            return ExitCode::FAILURE;
        }
    };
    let opts = small_card::Options { endpoint, metrics, cells, samples, decode_tokens };
    let report = small_card::run(&opts, &small_card::run_nvidia_smi);
    let json = match small_card::to_json(&report) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    print!("{json}");
    if let Some(path) = opt(args, "out") {
        if let Err(e) = std::fs::write(&path, &json) {
            eprintln!("error: {path}: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    if report.server.model_id.is_none() {
        eprintln!("error: no model answered at {}/v1/models: nothing was measured", report.endpoint);
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// `round-arms` (GitHub #778): the batch's legs, its table on stdout, exit 2
/// when a cell is flagged and 1 when the batch is void.
fn cmd_round_arms(args: &[String]) -> ExitCode {
    use ignis_bench::round_arms::{self, Batch};
    let parsed = (|| -> Result<round_arms::Options, String> {
        let batch = Batch::parse(&require(args, "batch")?)?;
        let whole = |key: &str, default: u64| -> Result<u64, String> {
            match opt(args, key) {
                None => Ok(default),
                Some(v) => v.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(|| format!("--{key} {v}: not a positive whole number")),
            }
        };
        let out = PathBuf::from(opt(args, "out").unwrap_or_else(|| format!(".scratch/round-arms/{}", batch.name())));
        Ok(round_arms::Options {
            baseline: PathBuf::from(require(args, "baseline")?),
            branch: PathBuf::from(require(args, "branch")?),
            artifact: PathBuf::from(require(args, "artifact")?),
            batch,
            legs: match opt(args, "legs") {
                Some(raw) => round_arms::parse_legs(&raw)?,
                None => batch.default_legs(),
            },
            reps: whole("reps", 2)? as usize,
            prompts: opt(args, "prompts").map(PathBuf::from).unwrap_or_else(|| out.join("prompts.json")),
            out,
            cells: opt(args, "cells").map(|raw| raw.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()),
            port: whole("port", 18778)? as u16,
            metrics_port: whole("metrics-port", 19778)? as u16,
            ready_timeout: std::time::Duration::from_secs(whole("ready-timeout", 900)?),
            stall: std::time::Duration::from_secs(whole("stall", 300)?),
        })
    })();
    let opts = match parsed {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    match round_arms::run(&opts) {
        Ok((_, summary)) => {
            print!("{}", round_arms::render(opts.batch, &summary));
            eprintln!("wrote {}", opts.out.join("summary.md").display());
            if summary.iter().any(|c| !c.flags.is_empty()) {
                ExitCode::from(2)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("error: the batch is void: {e}");
            ExitCode::FAILURE
        }
    }
}

/// An `expert-cache` run as its flags ask: the scenario's options (the
/// server's identity left for the command to fill), and the launch's.
struct ExpertCacheRun {
    opts: ignis_bench::expert_cache::Options,
    exe: PathBuf,
    artifact: PathBuf,
    port: u16,
    metrics_port: u16,
    ready_timeout: std::time::Duration,
}

/// The `expert-cache` flags as a run: `--load`, `--server`, `--artifact`, and
/// on the 32gb load `--corpus`, are required.
fn expert_cache_options(args: &[String]) -> Result<ExpertCacheRun, String> {
    use ignis_bench::expert_cache::{Load, Options, SmallCardCells, Thresholds, LEND_AFTER_VALUES};
    let load = Load::parse(&require(args, "load")?)?;
    let whole = |key: &str, default: u64| -> Result<u64, String> {
        match opt(args, key) {
            None => Ok(default),
            Some(v) => v.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(|| format!("--{key} {v}: not a positive whole number")),
        }
    };
    let port = |key: &str, default: u64| -> Result<u16, String> {
        let n = whole(key, default)?;
        u16::try_from(n).map_err(|_| format!("--{key} {n}: not a port"))
    };
    let positive = |key: &str, default: f64| -> Result<f64, String> {
        match opt(args, key) {
            None => Ok(default),
            Some(v) => v.parse::<f64>().ok().filter(|n| n.is_finite() && *n > 0.0).ok_or_else(|| format!("--{key} {v}: not a positive number")),
        }
    };
    let corpus = opt(args, "corpus").map(PathBuf::from);
    if load.runs_g3() && corpus.is_none() {
        return Err("--corpus is required for --load 32gb: g3's prompts are cut from it".to_string());
    }
    let artifact = PathBuf::from(require(args, "artifact")?);
    let cells = match opt(args, "ttft-cells") {
        None => SmallCardCells::default().cells,
        Some(raw) => raw
            .split(',')
            .map(|c| c.trim().parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(|| format!("--ttft-cells {raw}: not a list of prompt sizes")))
            .collect::<Result<_, _>>()?,
    };
    let d = Thresholds::default();
    let thresholds = Thresholds {
        bytes_per_token_max: positive("bytes-per-token-max", d.bytes_per_token_max)?,
        decode_16gb_min: positive("decode-16gb-min", d.decode_16gb_min)?,
        decode_32gb_min: positive("decode-32gb-min", d.decode_32gb_min)?,
        itl_p99_max: positive("itl-p99-max", d.itl_p99_max)?,
        g3_speed_min: positive("g3-speed-min", d.g3_speed_min)?,
        ttft_within_pct: positive("ttft-within-pct", d.ttft_within_pct)?,
    };
    let g3 = g3::G3Config {
        label: String::new(),
        profile: if load.runs_g3() { "rtx5090" } else { "none" }.to_string(),
        artifact: artifact.display().to_string(),
        session: String::new(),
        throughput: g3::ThroughputSpec::default(),
        itl: g3::ItlConfig::default(),
        corpus,
    };
    let opts = Options {
        load,
        passes: whole("passes", 2)? as usize,
        off_only: args.iter().any(|a| a == "--off-only"),
        lend_after: LEND_AFTER_VALUES.to_vec(),
        thresholds,
        out: PathBuf::from(opt(args, "out").unwrap_or_else(|| format!(".scratch/expert-cache/{}", load.name()))),
        server: String::new(),
        server_args: repeated_opt(args, "server-arg"),
        small_card: SmallCardCells { cells, samples: whole("samples", small_card::DEFAULT_SAMPLES as u64)? as usize, ..SmallCardCells::default() },
        g3,
        capture_max_tokens: equivalence::EQUIVALENCE_MAX_TOKENS,
        reload_timeout: std::time::Duration::from_secs(whole("reload-timeout", 900)?),
    };
    Ok(ExpertCacheRun {
        opts,
        exe: PathBuf::from(require(args, "server")?),
        artifact,
        port: port("port", 18787)?,
        metrics_port: port("metrics-port", 19787)?,
        ready_timeout: std::time::Duration::from_secs(whole("ready-timeout", 900)?),
    })
}

/// `expert-cache` (GitHub #787): the expert cache levers off and on, each
/// pass a launch of its own, the verdict on stdout and in `<out>`; exit 2
/// when a row is flagged and 1 when the run is void. `expert-cache compare`
/// judges two records' off arms.
fn cmd_expert_cache(args: &[String]) -> ExitCode {
    use ignis_bench::expert_cache;
    if args.first().map(String::as_str) == Some("compare") {
        return cmd_expert_cache_compare(&args[1..]);
    }
    let run = match expert_cache_options(args) {
        Ok(run) => run,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    // Every path absolute: a server starts in its pass's directory.
    let absolute = |p: &Path| std::path::absolute(p).map_err(|e| format!("{}: {e}", p.display()));
    let (exe, artifact, out) = match (absolute(&run.exe), absolute(&run.artifact), absolute(&run.opts.out)) {
        (Ok(exe), Ok(artifact), Ok(out)) => (exe, artifact, out),
        (exe, artifact, out) => {
            for e in [exe.err(), artifact.err(), out.err()].into_iter().flatten() {
                eprintln!("error: {e}");
            }
            return ExitCode::FAILURE;
        }
    };
    let mut opts = run.opts;
    opts.out = out.clone();
    opts.server = match expert_cache::server_identity(&exe) {
        Ok(identity) => identity,
        Err(e) => {
            eprintln!("error: --server: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = std::fs::create_dir_all(&out) {
        eprintln!("error: {}: {e}", out.display());
        return ExitCode::FAILURE;
    }
    let frontend = match open_frontend(&artifact.display().to_string()) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let config = out.join("config.yaml");
    let mut launcher =
        expert_cache::ServerLauncher::new(exe, artifact, opts.load, config, run.port, run.metrics_port, opts.server_args.clone(), run.ready_timeout);
    let tools = expert_cache::Tools { template: &frontend, tokenizer: frontend.tokenizer(), nvidia_smi: &small_card::run_nvidia_smi };
    let record = expert_cache::run(&opts, &mut launcher, &tools);
    drop(launcher);
    let verdict = expert_cache::verdict(&record);
    let text = expert_cache::render(&record, &verdict);
    print!("{text}");
    let path = out.join("verdict.txt");
    match std::fs::write(&path, &text) {
        Ok(()) => eprintln!("wrote {} and {}", out.join("expert-cache.json").display(), path.display()),
        Err(e) => eprintln!("error: {}: {e}", path.display()),
    }
    ExitCode::from(expert_cache::exit_code(&record, &verdict))
}

/// A `qwen4` run as its flags ask.
struct Qwen4Run {
    opts: ignis_bench::qwen4::Options,
    server_args: Vec<String>,
    port: u16,
    metrics_port: u16,
    ready_timeout: std::time::Duration,
}

fn qwen4_thresholds(args: &[String]) -> Result<ignis_bench::qwen4::Thresholds, String> {
    let positive = |key: &str, default: f64| -> Result<f64, String> {
        match opt(args, key) {
            None => Ok(default),
            Some(v) => v.parse::<f64>().ok().filter(|n| n.is_finite() && *n > 0.0).ok_or_else(|| format!("--{key} {v}: not a positive number")),
        }
    };
    let d = ignis_bench::qwen4::Thresholds::default();
    Ok(ignis_bench::qwen4::Thresholds {
        spec_gain_min: positive("spec-gain-min", d.spec_gain_min)?,
        spec_keep_min: positive("spec-keep-min", d.spec_keep_min)?,
        lanes_gain_min: positive("lanes-gain-min", d.lanes_gain_min)?,
        chunk_slower_max: positive("chunk-slower-max", d.chunk_slower_max)?,
        decode_16gb_min: positive("decode-16gb-min", d.decode_16gb_min)?,
        context_16gb_min: positive("context-16gb-min", f64::from(d.context_16gb_min))? as u32,
        host_ram_gib_max: positive("host-ram-gib-max", d.host_ram_gib_max)?,
    })
}

/// The `qwen4` flags as a run: `--server` and `--artifact` are required.
fn qwen4_options(args: &[String]) -> Result<Qwen4Run, String> {
    let numbers = |key: &str, default: Vec<u32>| -> Result<Vec<u32>, String> {
        match opt(args, key) {
            None => Ok(default),
            Some(raw) => raw
                .split(',')
                .map(|n| n.trim().parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(|| format!("--{key} {raw}: not a list of whole numbers")))
                .collect(),
        }
    };
    let port = |key: &str, default: u16| -> Result<u16, String> {
        opt(args, key).map_or(Ok(default), |v| v.parse().map_err(|_| format!("--{key} {v}: not a port")))
    };
    let mut opts = ignis_bench::qwen4::Options::new(require(args, "server")?, require(args, "artifact")?);
    opts.lanes = numbers("lanes", opts.lanes)?;
    if opts.lanes[0] != 1 || opts.lanes.windows(2).any(|w| w[0] >= w[1]) {
        return Err("--lanes: 1 first, then more at each step".to_string());
    }
    opts.chunks = numbers("chunks", opts.chunks)?;
    opts.out = opt(args, "out").map_or(opts.out, PathBuf::from);
    opts.thresholds = qwen4_thresholds(args)?;
    let ready = opt(args, "ready-timeout").map_or(Ok(900), |v| v.parse::<u64>().map_err(|_| format!("--ready-timeout {v}: not a number of seconds")))?;
    Ok(Qwen4Run {
        opts,
        server_args: repeated_opt(args, "server-arg"),
        port: port("port", 18807)?,
        metrics_port: port("metrics-port", 19807)?,
        ready_timeout: std::time::Duration::from_secs(ready),
    })
}

/// `qwen4` (GitHub #807): Qwen4-35B-A3B measured, the defaults that follow,
/// the table on stdout and in `<out>`.
fn cmd_qwen4(args: &[String]) -> ExitCode {
    match qwen4(args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn qwen4(args: &[String]) -> Result<u8, String> {
    use ignis_bench::{expert_cache, qwen4};
    if let Some(path) = opt(args, "from") {
        let thresholds = qwen4_thresholds(args)?;
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let record: qwen4::Record = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        if record.schema != qwen4::SCHEMA {
            return Err(format!("{path}: its schema is {}, this build reads {}", record.schema, qwen4::SCHEMA));
        }
        print!("{}", qwen4::render(&record, &thresholds));
        return Ok(qwen4::exit_code(&record, &thresholds));
    }
    let Qwen4Run { mut opts, server_args, port, metrics_port, ready_timeout } = qwen4_options(args)?;
    let users = qwen4::card_users()?;
    if !users.is_empty() {
        return Err(format!("the card is in use by {}: nothing started", users.join(", ")));
    }
    // Every path absolute: a server starts in its launch's directory.
    let absolute = |p: &Path| std::path::absolute(p).map_err(|e| format!("{}: {e}", p.display()));
    let (exe, artifact) = (absolute(Path::new(&opts.server))?, absolute(Path::new(&opts.artifact))?);
    if !artifact.is_file() {
        return Err(format!("--artifact {}: no such file", artifact.display()));
    }
    opts.out = absolute(&opts.out)?;
    opts.server = expert_cache::server_identity(&exe).map_err(|e| format!("--server: {e}"))?;
    std::fs::create_dir_all(&opts.out).map_err(|e| format!("{}: {e}", opts.out.display()))?;
    let config = opts.out.join("config.yaml");
    let mut server =
        expert_cache::ServerLauncher::of_model(qwen4::MODEL_ID, exe, artifact, config, port, metrics_port, server_args, ready_timeout);
    let record = qwen4::run(&opts, &mut server);
    drop(server);
    let text = qwen4::render(&record, &opts.thresholds);
    print!("{text}");
    let path = opts.out.join("table.md");
    std::fs::write(&path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
    eprintln!("wrote {} and {}", opts.out.join("qwen4.json").display(), path.display());
    Ok(qwen4::exit_code(&record, &opts.thresholds))
}

/// GitHub #880: the words `qwen4-compare` adds to build `name`'s command line
/// (`--baseline-arg` / `--candidate-arg`, each one word, in argv order).
fn compare_build_words(args: &[String], name: &str) -> Vec<String> {
    repeated_opt(args, &format!("{name}-arg"))
}

/// GitHub #854: the `IGNIS_` variables `qwen4-compare` gives build `name`'s
/// server (`--baseline-env` / `--candidate-env`, each one `KEY=VALUE`, in
/// argv order), beside the server's clock; any other variable is refused,
/// since a start under the profiler records its environment.
fn compare_build_env(args: &[String], name: &str) -> Result<Vec<(String, String)>, String> {
    repeated_opt(args, &format!("{name}-env"))
        .into_iter()
        .map(|word| match word.split_once('=') {
            Some((key, value)) if key.len() > "IGNIS_".len() && key.starts_with("IGNIS_") => Ok((key.to_string(), value.to_string())),
            _ => Err(format!("--{name}-env {word}: one IGNIS_ variable and its value, KEY=VALUE")),
        })
        .collect()
}

/// GitHub #886: one way `qwen4-compare` starts a build.
#[derive(Debug, Clone, PartialEq)]
struct Way {
    /// As the tables name it.
    name: String,
    /// The build whose server it starts, by its place in `--baseline`,
    /// `--candidate` order.
    build: usize,
    /// GitHub #854: the `IGNIS_` variables its server is given.
    env: Vec<(String, String)>,
    /// The words its command line adds.
    words: Vec<String>,
}

/// GitHub #886: the ways `qwen4-compare` starts its builds (`names`, in
/// `--baseline`, `--candidate` order): each build exact, with its own words,
/// then, unless `--exact-only`, the last of them again with the speed
/// options on, as `<name>-speed-options`. GitHub #929: with `--solo-widths`
/// each build exact at each width, `--model-prefill-chunk-solo` after its own
/// words, as `<name>-solo<width>`.
fn compare_ways(names: &[&str], args: &[String]) -> Result<Vec<Way>, String> {
    let widths: Vec<String> = match opt(args, "solo-widths") {
        Some(raw) => raw
            .split(',')
            .map(|w| match w.trim() {
                "auto" => Ok("auto".to_string()),
                w => w.parse::<u32>().ok().filter(|&n| n > 0).map(|n| n.to_string()).ok_or_else(|| format!("--solo-widths {raw}: widths of 1 or more, or auto, `,` between")),
            })
            .collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let mut ways = Vec::new();
    for (build, name) in names.iter().enumerate() {
        let (env, words) = (compare_build_env(args, name)?, compare_build_words(args, name));
        if widths.is_empty() {
            ways.push(Way { name: name.to_string(), build, env, words });
            continue;
        }
        for width in &widths {
            let words = words.iter().cloned().chain(["--model-prefill-chunk-solo".to_string(), width.clone()]).collect();
            ways.push(Way { name: format!("{name}-solo{width}"), build, env: env.clone(), words });
        }
    }
    if let Some(last) = ways.last().cloned().filter(|_| !args.iter().any(|a| a == "--exact-only")) {
        let words = last.words.into_iter().chain(ignis_bench::qwen4_compare::SPEED_OPTIONS_WORDS.map(String::from)).collect();
        ways.push(Way { name: format!("{}-speed-options", last.name), build: last.build, env: last.env, words });
    }
    Ok(ways)
}

/// GitHub #886: whether the last way is a build again with the speed options
/// on; GitHub #929: not merely one way more than the builds, which a run at
/// several solo widths has without them.
fn compare_has_speed_options(ways: &[Way]) -> bool {
    ways.last().is_some_and(|way| way.words.ends_with(&ignis_bench::qwen4_compare::SPEED_OPTIONS_WORDS.map(String::from)))
}

/// GitHub #850: the artifact each build loads (`names`, in `--baseline`,
/// `--candidate` order): its own `--<name>-artifact`, else the run's
/// `--artifact`; a build with neither is refused.
fn compare_artifacts(args: &[String], names: &[&str]) -> Result<Vec<PathBuf>, String> {
    let run = opt(args, "artifact");
    names
        .iter()
        .map(|name| {
            opt(args, &format!("{name}-artifact"))
                .or_else(|| run.clone())
                .map(PathBuf::from)
                .ok_or_else(|| format!("--{name}-artifact or --artifact is required: the artifact the {name} build loads"))
        })
        .collect()
}

/// GitHub #880: a build's identity as the tables name it: its server's, and
/// the variables (GitHub #854) and words its start adds, so two starts of one
/// server stay apart.
fn compare_build_identity(identity: &str, env: &[(String, String)], words: &[String]) -> String {
    let added: Vec<String> = env.iter().map(|(key, value)| format!("{key}={value}")).chain(words.iter().cloned()).collect();
    if added.is_empty() {
        identity.to_string()
    } else {
        format!("{identity} with {}", added.join(" "))
    }
}

/// `qwen4-compare` (GitHub #811): two builds compared on Qwen4-35B-A3B, the
/// tables on stdout and in `<out>`.
fn cmd_qwen4_compare(args: &[String]) -> ExitCode {
    match qwen4_compare(args) {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn qwen4_compare(args: &[String]) -> Result<u8, String> {
    use ignis_bench::qwen4_compare::{self as compare, Arm, IgnisServers, Options, Record};
    use ignis_bench::{expert_cache, qwen4};
    if let Some(path) = opt(args, "from") {
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
        let record: Record = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        if record.schema != compare::SCHEMA {
            return Err(format!("{path}: its schema is {}, this build reads {}", record.schema, compare::SCHEMA));
        }
        print!("{}", compare::render(&record));
        return Ok(compare::exit_code(&record));
    }
    let absolute = |p: &Path| std::path::absolute(p).map_err(|e| format!("{}: {e}", p.display()));
    let whole = |key: &str, default: usize| -> Result<usize, String> {
        opt(args, key).map_or(Ok(default), |v| v.parse::<usize>().map_err(|_| format!("--{key} {v}: not a whole number")))
    };
    let port = |key: &str, default: u16| -> Result<u16, String> {
        opt(args, key).map_or(Ok(default), |v| v.parse().map_err(|_| format!("--{key} {v}: not a port")))
    };
    let mut exes = vec![("baseline", absolute(Path::new(&require(args, "baseline")?))?)];
    if let Some(candidate) = opt(args, "candidate") {
        exes.push(("candidate", absolute(Path::new(&candidate))?));
    }
    // GitHub #850: each build on its own artifact, or the run's.
    let names: Vec<&str> = exes.iter().map(|(name, _)| *name).collect();
    let artifacts = compare_artifacts(args, &names)?.iter().map(|path| absolute(path.as_path())).collect::<Result<Vec<_>, _>>()?;
    for (name, artifact) in names.iter().zip(&artifacts) {
        if !artifact.is_file() {
            return Err(format!("the {name} build's artifact {}: no such file", artifact.display()));
        }
    }
    let artifact = opt(args, "artifact").map_or_else(|| Ok(artifacts[0].clone()), |a| absolute(Path::new(&a)))?;
    let out = absolute(&opt(args, "out").map_or(PathBuf::from(".scratch/qwen4-compare"), PathBuf::from))?;
    let identities = exes
        .iter()
        .map(|(name, exe)| expert_cache::server_identity(exe).map_err(|e| format!("--{name}: {e}")))
        .collect::<Result<Vec<_>, String>>()?;
    // GitHub #886: every build exact, then the last one with the speed options on.
    let ways = compare_ways(&names, args)?;
    let builds = ways.iter().map(|way| (way.name.clone(), compare_build_identity(&identities[way.build], &way.env, &way.words))).collect();
    let env: Vec<Vec<(String, String)>> = ways.iter().map(|way| way.env.clone()).collect();
    let trace = opt(args, "agent-trace").map_or(PathBuf::from("bench/traces/reuse-191-trace.jsonl"), PathBuf::from);
    let mut opts = Options::new(out.clone(), artifact.display().to_string(), builds, absolute(&trace)?);
    opts.build_artifacts = ways.iter().map(|way| artifacts[way.build].display().to_string()).collect();
    opts.speed_options = compare_has_speed_options(&ways);
    if args.iter().any(|a| a == "--smoke") {
        opts = opts.smallest();
    }
    if let Some(raw) = opt(args, "drafting") {
        opts.drafting = raw.split(',').map(|d| Arm::parse(d.trim())).collect::<Result<_, _>>()?;
    }
    opts.starts = whole("starts", opts.starts)?;
    if opts.starts < 2 && !opts.smoke {
        return Err("--starts: at least 2, or the run cannot say how far apart a build's starts are (--smoke runs one)".to_string());
    }
    if let Some(raw) = opt(args, "at-once") {
        // Each count at least 2: one request alone is measured anyway.
        let counts = raw.split(',').map(|n| n.trim().parse::<usize>().map(|n| n.max(2)).map_err(|_| format!("--at-once {raw}: whole numbers, `,` between")));
        opts.at_once = counts.collect::<Result<_, _>>()?;
    }
    opts.simulated_16gb = args.iter().any(|a| a == "--16gb");
    opts.simulated_12gb = args.iter().any(|a| a == "--12gb");
    if opts.simulated_16gb && opts.simulated_12gb {
        return Err("--16gb and --12gb: one small card's plan a run".to_string());
    }
    opts.agent_requests = whole("agent-requests", opts.agent_requests)?;
    opts.reply_tokens = whole("reply-tokens", opts.reply_tokens as usize)?.max(16) as u32;
    opts.long_tokens = whole("long-tokens", opts.long_tokens as usize)?.max(256) as u32;
    opts.longest_tokens = whole("longest-tokens", opts.longest_tokens as usize)? as u32;
    opts.samples = whole("samples", opts.samples)?.max(1);
    opts.kernels = !args.iter().any(|a| a == "--no-kernels");
    // GitHub #929: the cold prompts the start under the profiler reads alone, `0` for none.
    if let Some(raw) = opt(args, "read-tokens") {
        let lengths = raw.split(',').map(|n| n.trim().parse::<u32>().map_err(|_| format!("--read-tokens {raw}: whole numbers, `,` between, 0 for none")));
        opts.read_tokens = lengths.collect::<Result<Vec<u32>, String>>()?.into_iter().filter(|&n| n > 0).collect();
    }
    // GitHub #947: the long prompts from the text bank, or the filler generator's.
    if let Some(raw) = opt(args, "prompts") {
        opts.prompts = compare::Prompts::parse(&raw)?;
    }
    let ready = opt(args, "ready-timeout").map_or(Ok(900), |v| v.parse::<u64>().map_err(|_| format!("--ready-timeout {v}: not a number of seconds")))?;
    let users = qwen4::card_users()?;
    if !users.is_empty() {
        return Err(format!("the card is in use by {}: nothing started", users.join(", ")));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let (port, metrics_port) = (port("port", 18811)?, port("metrics-port", 19811)?);
    let launchers = ways
        .into_iter()
        .map(|way| {
            expert_cache::ServerLauncher::of_model(
                qwen4::MODEL_ID,
                exes[way.build].1.clone(),
                artifacts[way.build].clone(),
                out.join("config.yaml"),
                port,
                metrics_port,
                way.words,
                std::time::Duration::from_secs(ready),
            )
        })
        .collect::<Vec<_>>();
    let nsys = opt(args, "nsys").map(PathBuf::from).or_else(compare::find_nsys);
    // GitHub #951: the captures kept for a reading of their own.
    let mut servers = IgnisServers::new(launchers, nsys).with_env(env).keeping_captures(args.iter().any(|a| a == "--keep-capture"));
    let record = compare::run(&opts, &mut servers);
    drop(servers);
    let text = compare::render(&record);
    print!("{text}");
    let path = out.join("tables.md");
    std::fs::write(&path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
    eprintln!("wrote {} and {}", out.join("qwen4-compare.json").display(), path.display());
    Ok(compare::exit_code(&record))
}

/// The `decisions` flags as options: `--endpoint` and nothing else is
/// required; a list flag is comma-separated.
fn decisions_options(args: &[String]) -> Result<ignis_bench::decisions::Options, String> {
    use ignis_bench::decisions::{sets::Set, Options, Orders, Setting};
    // A saved run read again asks no server.
    let endpoint = match opt(args, "from") {
        Some(_) => opt(args, "endpoint").unwrap_or_default(),
        None => require(args, "endpoint")?,
    };
    let mut o = Options::new(endpoint);
    let list = |key: &str| opt(args, key).map(|v| v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>());
    let share = |key: &str, default: f64| -> Result<f64, String> {
        match opt(args, key) {
            None => Ok(default),
            Some(v) => v.parse::<f64>().ok().filter(|x| *x > 0.0 && *x < 1.0).ok_or_else(|| format!("--{key} {v}: not a number between 0 and 1")),
        }
    };
    o.label = opt(args, "label");
    if let Some(dir) = opt(args, "fixtures") {
        o.fixtures = dir.into();
    }
    if let Some(names) = list("sets") {
        o.sets = names.iter().map(|n| Set::parse(n).ok_or_else(|| format!("--sets {n}: not authored, entailment, twins, pointing or locate"))).collect::<Result<_, _>>()?;
    }
    if let Some(names) = list("undetermined") {
        o.settings = names.iter().map(|n| Setting::parse(n).ok_or_else(|| format!("--undetermined {n}: not off, hidden or answer"))).collect::<Result<_, _>>()?;
    }
    if let Some(efforts) = list("efforts") {
        o.efforts = efforts;
    }
    o.orders = match opt(args, "orders").as_deref() {
        None | Some("declared") => Orders::Declared,
        Some("both") => Orders::Both,
        Some(other) => return Err(format!("--orders {other}: not declared or both")),
    };
    o.share_line = share("share-line", o.share_line)?;
    o.box_iou = share("box-iou", o.box_iou)?;
    if let Some(values) = list("temperatures") {
        o.temperatures = values
            .iter()
            .map(|v| v.parse::<f64>().ok().filter(|t| t.is_finite() && *t > 0.0).ok_or_else(|| format!("--temperatures {v}: not a number above 0")))
            .collect::<Result<_, _>>()?;
    }
    o.against = opt(args, "against").map(Into::into);
    if let Some(v) = opt(args, "move-line") {
        o.move_line = v.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0).ok_or_else(|| format!("--move-line {v}: not a number of 0 or more"))?;
    }
    o.from = opt(args, "from").map(Into::into);
    if o.sets.is_empty() || o.settings.is_empty() || o.efforts.is_empty() {
        return Err("--sets, --undetermined and --efforts each name one at least".to_string());
    }
    Ok(o)
}

/// `decisions` (GitHub #999): the decisions' scenario against a running
/// server, its table on stdout, exit 1 when it is void and 3 when the model
/// serves no decision.
fn cmd_decisions(args: &[String]) -> ExitCode {
    use ignis_bench::decisions;
    let opts = match decisions_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let report = match &opts.from {
        Some(_) => decisions::from_saved(&opts),
        None => decisions::run(&opts),
    };
    match report {
        Ok(report) => {
            print!("{}", decisions::render(&report));
            if let Some(path) = opt(args, "out") {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => match std::fs::write(&path, json + "\n") {
                        Ok(()) => eprintln!("wrote {path}"),
                        Err(e) => eprintln!("error: {path}: {e}"),
                    },
                    Err(e) => eprintln!("error: {e}"),
                }
            }
            ExitCode::from(report.exit_code())
        }
        Err(e) => {
            eprintln!("error: the scenario is void: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `step-parts` (GitHub #854): the expert residency's step in its parts, off
/// a profiler's trace, a table on stdout.
fn cmd_step_parts(args: &[String]) -> ExitCode {
    let run = || -> Result<String, String> {
        let path = require(args, "trace")?;
        let whole = |key: &str| -> Result<Option<u64>, String> {
            opt(args, key).map(|v| v.parse::<u64>().map_err(|_| format!("--{key} {v}: not a whole number"))).transpose()
        };
        let tokens = whole("tokens")?.filter(|&n| n > 0).ok_or("--tokens: the tokens the traced rounds wrote, at least 1")?;
        let skip = whole("skip")?.unwrap_or(0) as usize;
        let file = std::fs::File::open(&path).map_err(|e| format!("{path}: {e}"))?;
        let parts = ignis_bench::step_parts::split(std::io::BufReader::new(file), skip).map_err(|e| format!("{path}: {e}"))?;
        Ok(ignis_bench::step_parts::render(&parts, tokens))
    };
    match run() {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `expert-cache compare`: #781's baseline, the off arm of a build without
/// the levers against the ported build's.
fn cmd_expert_cache_compare(args: &[String]) -> ExitCode {
    use ignis_bench::expert_cache::{self, Record};
    let read = |key: &str| require(args, key).and_then(|path| Record::read(Path::new(&path)));
    let within = match opt(args, "decode-within-pct") {
        None => Ok(expert_cache::DEFAULT_BASELINE_DECODE_PCT),
        Some(v) => v.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0).ok_or_else(|| format!("--decode-within-pct {v}: not a percent")),
    };
    match (read("base"), read("new"), within) {
        (Ok(base), Ok(new), Ok(within)) => {
            let (text, code) = expert_cache::comparison(&base, &new, within);
            print!("{text}");
            ExitCode::from(code)
        }
        (base, new, within) => {
            for e in [base.err(), new.err(), within.err()].into_iter().flatten() {
                eprintln!("error: {e}");
            }
            print_usage();
            ExitCode::FAILURE
        }
    }
}

/// The `overtake` flags as options: `--endpoint` and nothing else is required.
fn overtake_options(args: &[String]) -> Result<ignis_bench::overtake::Options, String> {
    use ignis_bench::overtake::Options;
    let mut o = Options::new(require(args, "endpoint")?);
    let number = |key: &str| -> Result<Option<f64>, String> {
        match opt(args, key) {
            None => Ok(None),
            Some(v) => v.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0).map(Some).ok_or_else(|| format!("--{key} {v}: not a number of zero or more")),
        }
    };
    if let Some(v) = opt(args, "share") {
        o.share = Some(v.parse::<u8>().ok().filter(|s| (1..=99).contains(s)).ok_or_else(|| format!("--share {v}: a percent from 1 to 99"))?);
    }
    if let Some(v) = opt(args, "long-tokens") {
        o.long_tokens = v.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| format!("--long-tokens {v}: not a positive whole number"))?;
    }
    if let Some(s) = number("entry-gap")? {
        o.entry_gap = std::time::Duration::from_secs_f64(s);
    }
    if let Some(s) = number("reload-timeout")? {
        o.reload_timeout = std::time::Duration::from_secs_f64(s);
    }
    if let Some(p) = number("margin")? {
        o.margin_pct = p;
    }
    if let Some(p) = number("improve")? {
        o.improve_pct = p;
    }
    if let Some(path) = opt(args, "image") {
        o.image = Some(std::fs::read(&path).map_err(|e| format!("--image {path}: {e}"))?);
    }
    o.retry = retry_bounds(args, o.retry)?;
    Ok(o)
}

/// `overtake` (GitHub #776): the scripted acceptance scenario of the overtake
/// share against a running server, its table on stdout, exit 2 when a flag
/// is raised and 1 when the scenario is void.
fn cmd_overtake(args: &[String]) -> ExitCode {
    use ignis_bench::overtake;
    let opts = match overtake_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let template = small_card::ServerTemplate::new(&opts.endpoint);
    let session = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    match overtake::run(&opts, &template, session) {
        Ok(report) => {
            print!("{}", overtake::render(&report));
            if let Some(path) = opt(args, "out") {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => match std::fs::write(&path, json + "\n") {
                        Ok(()) => eprintln!("wrote {path}"),
                        Err(e) => eprintln!("error: {path}: {e}"),
                    },
                    Err(e) => eprintln!("error: {e}"),
                }
            }
            ExitCode::from(report.exit_code())
        }
        Err(e) => {
            eprintln!("error: the scenario is void: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The `structured` flags as options: `--endpoint` and nothing else is required.
fn structured_options(args: &[String]) -> Result<ignis_bench::structured::Options, String> {
    use ignis_bench::structured::Options;
    let mut o = Options::new(require(args, "endpoint")?);
    let count = |key: &str, min: usize| -> Result<Option<usize>, String> {
        match opt(args, key) {
            None => Ok(None),
            Some(v) => v.parse::<usize>().ok().filter(|&n| n >= min).map(Some).ok_or_else(|| format!("--{key} {v}: not a whole number of {min} or more")),
        }
    };
    o.label = opt(args, "label");
    o.metrics = opt(args, "metrics");
    if let Some(n) = count("repeats", 1)? {
        o.repeats = n;
    }
    if let Some(n) = count("neighbours", 0)? {
        o.neighbours = n;
    }
    if let Some(n) = count("neighbour-tokens", 2)? {
        o.neighbour_tokens = n as u32;
    }
    if let Some(n) = count("answer-tokens", 2)? {
        o.answer_tokens = n as u32;
    }
    if let Some(v) = opt(args, "entry-gap") {
        o.entry_gap = v
            .parse::<f64>()
            .ok()
            .and_then(|s| std::time::Duration::try_from_secs_f64(s).ok())
            .ok_or_else(|| format!("--entry-gap {v}: not a number of seconds"))?;
    }
    if let Some(v) = opt(args, "drafts-kept-floor") {
        o.drafts_kept_floor = v
            .parse::<f64>()
            .ok()
            .filter(|floor| (0.0..=1.0).contains(floor))
            .ok_or_else(|| format!("--drafts-kept-floor {v}: not a share from 0 to 1"))?;
    }
    o.retry = retry_bounds(args, o.retry)?;
    Ok(o)
}

/// `structured` (GitHub #1005): the structured output scenario against a
/// running server, its table on stdout, exit 1 when it is void, 2 when the
/// requests beside a held one lost their drafts and 3 when the model serves
/// no held kind.
fn cmd_structured(args: &[String]) -> ExitCode {
    use ignis_bench::structured;
    let opts = match structured_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    match structured::run(&opts) {
        Ok(report) => {
            print!("{}", structured::render(&report));
            if let Some(path) = opt(args, "out") {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => match std::fs::write(&path, json + "\n") {
                        Ok(()) => eprintln!("wrote {path}"),
                        Err(e) => eprintln!("error: {path}: {e}"),
                    },
                    Err(e) => eprintln!("error: {e}"),
                }
            }
            ExitCode::from(report.exit_code())
        }
        Err(e) => {
            eprintln!("error: the scenario is void: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `ttft-pool`: one engine's TTFT records from independent launches, pooled
/// into the one record `g2` compares ([`ttft::pool_launches`]).
fn cmd_ttft_pool(args: &[String]) -> ExitCode {
    let out = match require(args, "out") {
        Ok(out) => out,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let mut launches = Vec::new();
    for path in repeated_opt(args, "launch") {
        match ttft::Record::read(Path::new(&path)) {
            Ok(record) => launches.push(record),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let pooled = match ttft::pool_launches(&launches) {
        Ok(pooled) => pooled,
        Err(refusal) => {
            eprintln!("ttft-pool REFUSED: {refusal}");
            return ExitCode::FAILURE;
        }
    };
    print!("{}", pooled.render());
    if let Err(e) = pooled.write(Path::new(&out)) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("wrote {out}");
    ExitCode::SUCCESS
}

/// `g2` (P2-05, GitHub #87): the G2 verdict over two TTFT records. Refuses
/// outright — rather than reporting a failure — when the two records do not
/// support a comparison: one session, the same cells, every sample cold.
fn cmd_g2(args: &[String]) -> ExitCode {
    let (ours_path, ref_path) = match (require(args, "ours"), require(args, "ref")) {
        (Ok(o), Ok(r)) => (o, r),
        (o, r) => {
            for err in [o.err(), r.err()].into_iter().flatten() {
                eprintln!("{err}");
            }
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let ours = match ttft::Record::read(Path::new(&ours_path)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let reference = match ttft::Record::read(Path::new(&ref_path)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut verdict = match g2::check(&ours, &reference) {
        Ok(v) => v,
        Err(refusal) => {
            eprintln!("G2 detector check REFUSED: {refusal}");
            return ExitCode::FAILURE;
        }
    };
    verdict.notes.extend(repeated_opt(args, "note"));
    print!("{}", verdict.render());
    if let Some(path) = opt(args, "out") {
        if let Err(e) = verdict.write(Path::new(&path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    if verdict.passed {
        ExitCode::SUCCESS
    } else {
        eprintln!("G2 below the detector's threshold (ratio <= {} per cell; no gate, ADR 0082)", verdict.threshold);
        ExitCode::FAILURE
    }
}

/// `g3` (P3-07, GitHub #100): measure the C=1 / C=4 / ITL cells (spec 03)
/// against one OpenAI-compatible endpoint. The record it writes is one half
/// of a G3 verdict; `g3-gate` compares two of them.
fn cmd_g3(args: &[String]) -> ExitCode {
    let (endpoint, artifact) = match (require(args, "endpoint"), require(args, "artifact")) {
        (Ok(e), Ok(a)) => (e, a),
        (e, a) => {
            for err in [e.err(), a.err()].into_iter().flatten() {
                eprintln!("{err}");
            }
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let label = opt(args, "label").unwrap_or_else(|| "ignis".into());
    let profile = opt(args, "profile").unwrap_or_else(|| "unrecorded".into());
    // One session: the *same* session id must be passed to both
    // engines' runs.
    let session = opt(args, "session").unwrap_or_else(new_session_id);
    let out = opt(args, "out");
    let corpus = opt(args, "corpus").map(PathBuf::from);
    if let Some(path) = &corpus {
        // Fail before any request is sent: a missing corpus file would
        // otherwise fail every cell (and the gate) with a late error.
        if !path.is_file() {
            eprintln!("error: --corpus file not found: {path:?}");
            return ExitCode::FAILURE;
        }
        eprintln!(
            "corpus mode: prompts are cut from {path:?} (detokenized windows, no filler growth — \
             needed at the ITL cell's 32,768-token prefiller scale)"
        );
    }

    let frontend = match open_frontend(&artifact) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ep = endpoint_for(&endpoint);
    let engine = match ep.list_models() {
        Ok(models) if !models.is_empty() => {
            eprintln!("engine {endpoint}: {}", models.join(", "));
            models[0].clone()
        }
        Ok(_) => {
            eprintln!("error: engine {endpoint} reports no loaded model");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    // GitHub #426: say which EOS control the ITL lanes carry, since ignis
    // refuses the reference's.
    match ep.eos_control() {
        Ok(control) => {
            let eos = ttft::PromptTemplate::eos_token_ids(&frontend);
            eprintln!("ITL decode lanes suppress EOS with {}", control.apply(serde_json::json!({}), &eos));
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    }
    eprintln!("g3 session {session}: C=1 / C=4 / ITL against {label}");

    let cfg = g3::G3Config {
        label,
        profile,
        artifact,
        session,
        throughput: g3::ThroughputSpec::default(),
        itl: g3::ItlConfig::default(),
        corpus,
    };
    let record = g3::measure(&ep, &frontend, engine, endpoint, &cfg);
    print!("{}", record.render());

    if let Some(path) = &out {
        if let Err(e) = record.write(Path::new(path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    let contaminated = !record.c1.all_cold() || !record.c4.all_cold() || !record.itl.all_cold();
    if contaminated {
        eprintln!(
            "error: at least one cell did not produce a full set of cold/complete samples — \
             this record cannot decide the gate"
        );
        ExitCode::FAILURE
    } else {
        eprintln!("all cells cold; pass --session {} to the other engine's run", cfg.session);
        ExitCode::SUCCESS
    }
}

/// `g3-gate` (P3-07, GitHub #100): the G3 verdict over two records. Refuses
/// outright — rather than reporting a failure — when the two records do not
/// support a comparison in one session.
fn cmd_g3_gate(args: &[String]) -> ExitCode {
    let (ours_path, ref_path) = match (require(args, "ours"), require(args, "ref")) {
        (Ok(o), Ok(r)) => (o, r),
        (o, r) => {
            for err in [o.err(), r.err()].into_iter().flatten() {
                eprintln!("{err}");
            }
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let ours = match g3::Record::read(Path::new(&ours_path)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let reference = match g3::Record::read(Path::new(&ref_path)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut verdict = match g3_gate::check(&ours, &reference) {
        Ok(v) => v,
        Err(refusal) => {
            eprintln!("G3 detector check REFUSED: {refusal}");
            return ExitCode::FAILURE;
        }
    };
    verdict.notes.extend(repeated_opt(args, "note"));
    print!("{}", verdict.render());
    if let Some(path) = opt(args, "out") {
        if let Err(e) = verdict.write(Path::new(&path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    if verdict.passed {
        if let Some(warning) = &verdict.itl.warning {
            eprintln!("G3 within the detector's threshold, but flagged: {warning}");
        }
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "G3 below the detector's threshold (tok/s ratio >= {} on C=1/C=4, ITL p95 ratio <= {} clean / \
             <= {} tolerated-with-warning; no gate, ADR 0082)",
            verdict.throughput_threshold, verdict.itl_pass_threshold, verdict.itl_fail_threshold
        );
        ExitCode::FAILURE
    }
}

/// `g4` (P4-01, GitHub #117): replay the load trace and measure the
/// needle-retrieval cells against one OpenAI-compatible endpoint. The
/// record it writes is one *launch* of one engine; `g4-gate` pools at
/// least two of them per engine into a verdict.
fn cmd_g4(args: &[String]) -> ExitCode {
    let (endpoint, artifact, trace_path) = match (
        require(args, "endpoint"),
        require(args, "artifact"),
        require(args, "trace"),
    ) {
        (Ok(e), Ok(a), Ok(t)) => (e, a, t),
        (e, a, t) => {
            for err in [e.err(), a.err(), t.err()].into_iter().flatten() {
                eprintln!("{err}");
            }
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let label = opt(args, "label").unwrap_or_else(|| "ignis".into());
    let profile = opt(args, "profile").unwrap_or_else(|| "unrecorded".into());
    // One session: the *same* session id must be passed to every
    // launch of both engines.
    let session = opt(args, "session").unwrap_or_else(new_session_id);
    let out = opt(args, "out");
    let conc = opt(args, "conc").and_then(|v| v.parse::<usize>().ok()).unwrap_or(8);
    let corpus = opt(args, "corpus").map(PathBuf::from);
    if let Some(path) = &corpus {
        // Fail before any request is sent: a missing corpus file would
        // otherwise fail every needle cell with a late error.
        if !path.is_file() {
            eprintln!("error: --corpus file not found: {path:?}");
            return ExitCode::FAILURE;
        }
        eprintln!(
            "corpus mode: needle haystacks are cut from {path:?} (bounded generation, no filler \
             growth — needed at the needle cell's 64K/128K scale)"
        );
    }

    let trace_bytes = match std::fs::read(&trace_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: read {trace_path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    // The bytes are hashed as-is (`trace_sha256`), so parsing must fail
    // loudly on invalid UTF-8 rather than lossily substitute — a mangled
    // trace would parse to something other than the bytes the hash
    // actually names (`Trace::from_path`'s `read_to_string` has the same
    // strictness; this path keeps the raw bytes around for the hash, so it
    // cannot reuse that helper directly).
    let trace_text = match String::from_utf8(trace_bytes.clone()) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {trace_path} is not valid UTF-8: {e}");
            return ExitCode::FAILURE;
        }
    };
    let trace = match Trace::from_jsonl(&trace_text) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let frontend = match open_frontend(&artifact) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ep = endpoint_for(&endpoint);
    let engine = match ep.list_models() {
        Ok(models) if !models.is_empty() => {
            eprintln!("engine {endpoint}: {}", models.join(", "));
            models[0].clone()
        }
        Ok(_) => {
            eprintln!("error: engine {endpoint} reports no loaded model");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("g4 session {session}: trace replay + needle retrieval against {label}");

    let ep: Arc<dyn Endpoint> = Arc::new(ep);
    let cfg = g4::G4Config {
        label,
        profile,
        artifact,
        session,
        needle_context_tokens: vec![g4::NEEDLE_CONTEXT_64K, g4::NEEDLE_CONTEXT_128K],
        replay: ReplayConfig { max_concurrency: conc, time_scale: 1.0 },
        corpus,
    };
    let record = g4::measure(ep, &frontend, engine, endpoint, &trace, &trace_bytes, &cfg);
    print!("{}", record.render());

    if let Some(path) = &out {
        if let Err(e) = record.write(Path::new(path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    let all_needles_ok = record.needles.iter().all(|n| n.passed());
    if all_needles_ok {
        eprintln!("all needle cells retrieved; pass --session {} to the other launches", cfg.session);
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "error: at least one needle-retrieval cell missed or failed — this record still \
             writes, but a G4 verdict built from it will fail that floor"
        );
        ExitCode::FAILURE
    }
}

/// `g4-gate` (P4-01, GitHub #117): the pooled G4 verdict over at least two
/// launches per engine. Refuses outright — rather than
/// reporting a failure — when the launches do not support a live/live
/// comparison (different sessions, different trace hashes, a missing
/// cell).
fn cmd_g4_gate(args: &[String]) -> ExitCode {
    let ours_paths = repeated_opt(args, "ours");
    let ref_paths = repeated_opt(args, "ref");
    if ours_paths.is_empty() || ref_paths.is_empty() {
        eprintln!("--ours and --ref must each be passed at least once (repeat the flag per launch)");
        print_usage();
        return ExitCode::FAILURE;
    }
    let load = |paths: &[String]| -> Result<Vec<g4::Record>, String> {
        paths.iter().map(|p| g4::Record::read(Path::new(p))).collect()
    };
    let ours = match load(&ours_paths) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let reference = match load(&ref_paths) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut verdict = match g4_gate::check(&ours, &reference) {
        Ok(v) => v,
        Err(refusal) => {
            eprintln!("G4 detector check REFUSED: {refusal}");
            return ExitCode::FAILURE;
        }
    };
    verdict.notes.extend(repeated_opt(args, "note"));
    print!("{}", verdict.render());
    if let Some(path) = opt(args, "out") {
        if let Err(e) = verdict.write(Path::new(&path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    if verdict.passed {
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "G4 below the detector's threshold (pooled tok/s ratio >= {} per class and aggregate, every \
             needle cell retrieved; no gate, ADR 0082)",
            verdict.threshold
        );
        ExitCode::FAILURE
    }
}

/// `g5` (P5-07, GitHub #151): g3's C=1 throughput cell (and its
/// committed-token counter), measured at three prompt depths (24K/98K/196K)
/// against one OpenAI-compatible endpoint, or at `--depths` with `--lanes`
/// sequences each (GitHub #578). The record it writes is one
/// *launch* of one engine; `g5-gate` pools at least two of them per engine
/// into a per-depth verdict.
fn cmd_g5(args: &[String]) -> ExitCode {
    let (endpoint, artifact) = match (require(args, "endpoint"), require(args, "artifact")) {
        (Ok(e), Ok(a)) => (e, a),
        (e, a) => {
            for err in [e.err(), a.err()].into_iter().flatten() {
                eprintln!("{err}");
            }
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let label = opt(args, "label").unwrap_or_else(|| "ignis".into());
    let profile = opt(args, "profile").unwrap_or_else(|| "unrecorded".into());
    // One session: the *same* session id must be passed to every
    // launch of both engines.
    let session = opt(args, "session").unwrap_or_else(new_session_id);
    let committed_tokens =
        opt(args, "committed-tokens").and_then(|v| v.parse::<u32>().ok()).unwrap_or(g5::COMMITTED_TOKENS);
    let out = opt(args, "out");
    let corpus = opt(args, "corpus").map(PathBuf::from);
    if let Some(path) = &corpus {
        // Fail before any request is sent: a missing corpus file would
        // otherwise fail every depth cell with a late error.
        if !path.is_file() {
            eprintln!("error: --corpus file not found: {path:?}");
            return ExitCode::FAILURE;
        }
        eprintln!(
            "corpus mode: prompts are cut from {path:?} (detokenized windows, no filler growth — \
             needed at the 24K-196K depth scale)"
        );
    }

    let frontend = match open_frontend(&artifact) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (depths, lanes) = match g5_cell_options(args) {
        Ok(cell) => cell,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let sampling = match sampling_or_exit(args) {
        Ok(sampling) => sampling,
        Err(code) => return code,
    };
    let ep = endpoint_for(&endpoint).with_sampling(sampling);
    let engine = match ep.list_models() {
        Ok(models) if !models.is_empty() => {
            eprintln!("engine {endpoint}: {}", models.join(", "));
            models[0].clone()
        }
        Ok(_) => {
            eprintln!("error: engine {endpoint} reports no loaded model");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let at: Vec<String> = depths.iter().map(|depth| format!("{}K", depth / 1024)).collect();
    let per_depth = if lanes == 1 { String::new() } else { format!(", {lanes} lanes a depth") };
    eprintln!("g5 session {session}: committed tok/s @{}{per_depth} against {label}", at.join("/"));

    let cfg = g5::G5Config { label, profile, artifact, session, committed_tokens, corpus, depths, lanes, sampling };
    let record = g5::measure(&ep, &frontend, engine, endpoint, &cfg);
    print!("{}", record.render());

    if let Some(path) = &out {
        if let Err(e) = record.write(Path::new(path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    if record.all_cold() {
        eprintln!("all depth cells cold; pass --session {} to the other engine's run", cfg.session);
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "error: at least one depth cell did not produce a full set of cold/complete samples — \
             this record cannot decide the gate"
        );
        ExitCode::FAILURE
    }
}

/// `g5-gate` (P5-07, GitHub #151): the pooled G5 verdict over at least two
/// launches per engine, one ratio per depth. Refuses outright —
/// rather than reporting a failure — when the launches do not support a
/// live/live comparison (different sessions, a missing depth cell) or fewer
/// than two launches are given per side.
fn cmd_g5_gate(args: &[String]) -> ExitCode {
    let ours_paths = repeated_opt(args, "ours");
    let ref_paths = repeated_opt(args, "ref");
    if ours_paths.is_empty() || ref_paths.is_empty() {
        eprintln!("--ours and --ref must each be passed at least once (repeat the flag per launch)");
        print_usage();
        return ExitCode::FAILURE;
    }
    let load = |paths: &[String]| -> Result<Vec<g5::Record>, String> {
        paths.iter().map(|p| g5::Record::read(Path::new(p))).collect()
    };
    let ours = match load(&ours_paths) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let reference = match load(&ref_paths) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut verdict = match g5_gate::check(&ours, &reference) {
        Ok(v) => v,
        Err(refusal) => {
            eprintln!("G5 detector check REFUSED: {refusal}");
            return ExitCode::FAILURE;
        }
    };
    verdict.notes.extend(repeated_opt(args, "note"));
    print!("{}", verdict.render());
    if let Some(path) = opt(args, "out") {
        if let Err(e) = verdict.write(Path::new(&path)) {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    if verdict.passed {
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "G5 below the detector's threshold (pooled committed tok/s ratio >= {} at every depth; no gate, ADR 0082)",
            verdict.threshold
        );
        ExitCode::FAILURE
    }
}

/// Where one side of `g5-equivalence` comes from: a live endpoint, or a
/// capture file an earlier launch wrote (`g5-equivalence capture`, #156).
#[derive(Debug, Clone, PartialEq)]
enum EquivalenceSide {
    Endpoint(String),
    Capture(String),
}

/// Resolve `--<side> <url>` / `--<side>-capture <file>`: exactly one of the
/// two must be given.
fn equivalence_side(args: &[String], side: &str) -> Result<EquivalenceSide, String> {
    let capture_key = format!("{side}-capture");
    match (opt(args, side), opt(args, &capture_key)) {
        (Some(url), None) => Ok(EquivalenceSide::Endpoint(url)),
        (None, Some(path)) => Ok(EquivalenceSide::Capture(path)),
        _ => Err(format!(
            "exactly one of --{side} <url> or --{capture_key} <capture.json> is required"
        )),
    }
}

/// Take one side's capture from a live endpoint: check it answers, then run
/// the canaries through it.
fn capture_endpoint(
    url: &str,
    side: equivalence::Side,
    session: &str,
    artifact: Option<&str>,
    max_tokens: u32,
) -> Result<equivalence::Capture, String> {
    let side_name = side.as_str();
    let artifact = artifact
        .ok_or_else(|| format!("--artifact is required to capture {side_name} from {url}"))?;
    let frontend = open_frontend(artifact)?;
    let endpoint = endpoint_for(url);
    endpoint.list_models().map_err(|e| format!("{side_name} endpoint {url}: {e}"))?;
    equivalence::capture(&endpoint, frontend.tokenizer(), max_tokens, side, session)
        .map_err(|e| format!("{side_name}: {e}"))
}

/// `g5-equivalence capture --endpoint <url> --artifact <a> --out <file>`:
/// one side of the check against the launch that is live now (#156).
fn cmd_g5_equivalence_capture(args: &[String]) -> ExitCode {
    let side = require(args, "side").and_then(|s| equivalence::Side::parse(&s));
    let (url, out, side, session) =
        match (require(args, "endpoint"), require(args, "out"), side, require(args, "session")) {
            (Ok(u), Ok(o), Ok(s), Ok(n)) => (u, o, s, n),
            (u, o, s, n) => {
                for err in [u.err(), o.err(), s.err(), n.err()].into_iter().flatten() {
                    eprintln!("{err}");
                }
                print_usage();
                return ExitCode::FAILURE;
            }
        };
    let max_tokens = opt(args, "max-tokens")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(equivalence::EQUIVALENCE_MAX_TOKENS);
    let artifact = opt(args, "artifact");
    let captured = match capture_endpoint(&url, side, &session, artifact.as_deref(), max_tokens) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = captured.write(Path::new(&out)) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("wrote {out} ({} canaries, max_tokens {})", captured.canaries.len(), max_tokens);
    ExitCode::SUCCESS
}

/// `g5-equivalence` (P5-07, GitHub #151): the phase 5 correctness oracle —
/// the canary suite run greedy with speculation on and off, each side a live
/// endpoint or a capture an earlier launch wrote (#156), compared
/// token-for-token for exact equality. Exits non-zero on the first
/// divergence, naming the canary and the position.
fn cmd_g5_equivalence(args: &[String]) -> ExitCode {
    if args.first().map(String::as_str) == Some("capture") {
        return cmd_g5_equivalence_capture(&args[1..]);
    }
    let (on_side, off_side) = match (
        equivalence_side(args, "spec-on"),
        equivalence_side(args, "spec-off"),
    ) {
        (Ok(a), Ok(b)) => (a, b),
        (a, b) => {
            for err in [a.err(), b.err()].into_iter().flatten() {
                eprintln!("{err}");
            }
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let max_tokens = opt(args, "max-tokens")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(equivalence::EQUIVALENCE_MAX_TOKENS);
    let out = opt(args, "out");
    let artifact = opt(args, "artifact");
    let session = opt(args, "session").unwrap_or_else(new_session_id);
    let both_captures = matches!(
        (&on_side, &off_side),
        (EquivalenceSide::Capture(_), EquivalenceSide::Capture(_))
    );
    if both_captures && opt(args, "max-tokens").is_some() {
        eprintln!("note: --max-tokens is ignored: both sides are captures, which carry their own budget");
    }

    let load = |source: &EquivalenceSide, side: equivalence::Side| match source {
        EquivalenceSide::Endpoint(url) => {
            capture_endpoint(url, side, &session, artifact.as_deref(), max_tokens)
        }
        EquivalenceSide::Capture(path) => equivalence::Capture::read(Path::new(path)),
    };
    let results = match load(&on_side, equivalence::Side::SpecOn)
        .and_then(|on| load(&off_side, equivalence::Side::SpecOff).map(|off| (on, off)))
        .and_then(|(on, off)| equivalence::compare_captures(&on, &off))
    {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    for r in &results {
        println!(
            "canary {:<16} {}{}",
            r.id,
            if r.equivalent() { "EQUIVALENT" } else { "DIVERGENT" },
            match r.first_divergence {
                Some(pos) => format!("  first divergence @ {pos}"),
                None => String::new(),
            }
        );
    }
    if let Some(path) = &out {
        let json = match serde_json::to_string_pretty(&results) {
            Ok(j) => j,
            Err(e) => {
                eprintln!("error: serialize the equivalence report: {e}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(e) = std::fs::write(path, json) {
            eprintln!("error: write {path}: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("wrote {path}");
    }
    match equivalence::first_failure(&results) {
        None => {
            eprintln!("all canaries equivalent: greedy spec-on == spec-off");
            ExitCode::SUCCESS
        }
        Some((id, pos)) => {
            eprintln!("error: canary {id} diverged at position {pos}: speculation changed greedy output");
            ExitCode::FAILURE
        }
    }
}

/// `oracle record` / `oracle compare` (P1-04, GitHub #40): dispatch on the
/// oracle sub-subcommand.
fn cmd_oracle(args: &[String]) -> ExitCode {
    match args.first().map(String::as_str) {
        Some("record") => cmd_oracle_record(&args[1..]),
        Some("compare") => cmd_oracle_compare(&args[1..]),
        _ => {
            eprintln!("oracle: expected `record` or `compare`");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

/// Open the artifact's frontend set (`ignis-artifact`) — its `.tokenizer()`
/// is what the recorder/comparer tokenize canary text with. `FrontendSet`
/// owns its parsed tokenizer (not borrowed from the `Reader`), so the
/// reader is dropped once extraction succeeds.
fn open_frontend(artifact_path: &str) -> Result<ignis_artifact::FrontendSet, String> {
    let reader = ignis_artifact::Reader::open(Path::new(artifact_path))
        .map_err(|e| format!("open artifact {artifact_path}: {e}"))?;
    ignis_artifact::FrontendSet::from_reader(&reader)
        .map_err(|e| format!("read the frontend set from {artifact_path}: {e}"))
}

fn cmd_oracle_record(args: &[String]) -> ExitCode {
    let endpoint = match require(args, "endpoint") {
        Ok(u) => u,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let artifact = match require(args, "artifact") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let out = match require(args, "out") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let max_tokens = opt(args, "max-tokens")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(32);

    let frontend = match open_frontend(&artifact) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ep = endpoint_for(&endpoint);
    let model = match ep.list_models() {
        Ok(models) if !models.is_empty() => {
            eprintln!("engine {endpoint}: {}", models.join(", "));
            models[0].clone()
        }
        Ok(_) => {
            eprintln!("error: engine {endpoint} reports no loaded model");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let fixture = match oracle::record(&ep, frontend.tokenizer(), model, max_tokens) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    for p in &fixture.prompts {
        println!("recorded {:<16} {} tokens", p.id, p.token_ids.len());
    }
    if let Err(e) = fixture.write(Path::new(&out)) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("wrote {out}");
    ExitCode::SUCCESS
}

fn cmd_oracle_compare(args: &[String]) -> ExitCode {
    let fixture_path = match require(args, "fixture") {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };
    let first_n = opt(args, "first-n").and_then(|v| v.parse::<usize>().ok()).unwrap_or(32);

    let oracle_fixture = match Fixture::read(Path::new(&fixture_path)) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // The candidate side: either a pre-recorded fixture (`--candidate`, a
    // token list already tokenized the same way) or a live endpoint
    // (`--endpoint` + `--artifact`, recorded fresh through the same
    // recorder).
    let candidate_fixture = if let Some(candidate_path) = opt(args, "candidate") {
        match Fixture::read(Path::new(&candidate_path)) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let endpoint = match require(args, "endpoint") {
            Ok(u) => u,
            Err(e) => {
                eprintln!("{e}: (or pass --candidate <fixture.json>)");
                print_usage();
                return ExitCode::FAILURE;
            }
        };
        let artifact = match require(args, "artifact") {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{e}");
                print_usage();
                return ExitCode::FAILURE;
            }
        };
        let frontend = match open_frontend(&artifact) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        };
        let ep = endpoint_for(&endpoint);
        if let Err(e) = ep.list_models() {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
        match oracle::record(&ep, frontend.tokenizer(), "candidate".into(), oracle_fixture.max_tokens) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    let results = match oracle::compare_fixtures(&oracle_fixture, &candidate_fixture, first_n) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    for r in &results {
        println!(
            "canary {:<16} agreement={:.1}% ({}/{}){}",
            r.id,
            r.agreement * 100.0,
            r.agree,
            r.compared,
            match r.first_divergence {
                Some(pos) => format!("  first divergence @ {pos}"),
                None => String::new(),
            }
        );
    }
    let overall = oracle::overall_agreement(&results);
    println!("overall free-running agreement: {:.1}%", overall * 100.0);
    // Free-running comparison is a DIAGNOSTIC, not the G1 floor (ADR 0082). A
    // single divergence changes the candidate's own prefix and decorrelates
    // every later position, so a low figure here means "the continuations
    // parted ways", not "the forward pass is broken". The G1 correctness
    // floor is teacher-forced next-token agreement
    // (`oracle::score_teacher_forced`), driven by the GPU-profile test
    // `crates/server/tests/oracle_teacher_forced_gpu.rs`. So this command
    // reports and never fails the process on the agreement figure.
    println!(
        "note: free-running agreement is informational only. The G1 \
         correctness floor is teacher-forced next-token agreement >= {:.0}%, \
         measured by the GPU profile.",
        oracle::G1_AGREEMENT_FLOOR * 100.0
    );
    ExitCode::SUCCESS
}

fn load_run(path: &str) -> Result<Run, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("parse {path}: {e}"))
}

fn load_canaries(path: &str) -> Result<Vec<CanaryResult>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("parse {path}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    /// GitHub #880: `qwen4-compare` hands each build the words named for it,
    /// flags among them, and names a build by them beside its server's.
    #[test]
    fn qwen4_compare_hands_each_build_its_own_words() {
        let args = argv(&[
            "--baseline", "a.exe", "--candidate", "a.exe", "--candidate-arg", "--model-prefill-dense-activations",
            "--artifact", "q.ninfer", "--candidate-arg", "fp8",
        ]);
        assert_eq!(compare_build_words(&args, "candidate"), vec!["--model-prefill-dense-activations", "fp8"]);
        assert!(compare_build_words(&args, "baseline").is_empty());
        assert_eq!(opt(&args, "candidate").as_deref(), Some("a.exe"), "the build's own flag reads past its words");
        assert_eq!(compare_build_identity("ignis-server 0.11.3 (abc)", &[], &[]), "ignis-server 0.11.3 (abc)");
        assert_eq!(
            compare_build_identity("ignis-server 0.11.3 (abc)", &[], &compare_build_words(&args, "candidate")),
            "ignis-server 0.11.3 (abc) with --model-prefill-dense-activations fp8"
        );
    }

    /// GitHub #854: `qwen4-compare` hands a build the `IGNIS_` variables
    /// named for it, and names the build by them before its words; any other
    /// variable, or a word without a value, is refused by its flag.
    #[test]
    fn qwen4_compare_hands_each_build_its_own_variables() {
        let args = argv(&[
            "--baseline", "a.exe", "--candidate", "a.exe", "--baseline-env", "IGNIS_FN_FIXED_SLOTS=0", "--artifact", "q.ninfer",
            "--baseline-arg", "--model-max-context", "--baseline-arg", "4096",
        ]);
        let env = compare_build_env(&args, "baseline").unwrap();
        assert_eq!(env, vec![("IGNIS_FN_FIXED_SLOTS".to_string(), "0".to_string())]);
        assert!(compare_build_env(&args, "candidate").unwrap().is_empty());
        assert_eq!(compare_build_identity("ignis-server 0.11.3 (abc)", &env, &[]), "ignis-server 0.11.3 (abc) with IGNIS_FN_FIXED_SLOTS=0");
        assert_eq!(
            compare_build_identity("ignis-server 0.11.3 (abc)", &env, &compare_build_words(&args, "baseline")),
            "ignis-server 0.11.3 (abc) with IGNIS_FN_FIXED_SLOTS=0 --model-max-context 4096"
        );
        for refused in ["PATH=x", "IGNIS_FN_FIXED_SLOTS", "=0", "IGNIS_=1"] {
            let err = compare_build_env(&argv(&["--baseline-env", refused]), "baseline").unwrap_err();
            assert!(err.starts_with(&format!("--baseline-env {refused}: ")), "{err}");
        }
        // The speed options' way of the last build keeps its variables.
        let ways = compare_ways(&["baseline"], &argv(&["--baseline", "a.exe", "--baseline-env", "IGNIS_FN_FIXED_SLOTS=0"])).unwrap();
        assert!(ways.iter().all(|w| w.env == env), "{ways:?}");
    }

    /// GitHub #855: a recording of the routing reaches the server through
    /// `--baseline-env` alone (the launcher drops the shell's `IGNIS_`
    /// variables): the trace's directory whole, its spaces and a `=` of its
    /// own kept, beside the fixed slots' switch, on the one way
    /// `--exact-only` leaves.
    #[test]
    fn qwen4_compare_hands_the_routing_trace_its_directory_whole() {
        let args = argv(&[
            "--baseline", "a.exe", "--exact-only", "--baseline-env", "IGNIS_FN_FIXED_SLOTS=0", "--baseline-env",
            "IGNIS_ROUTING_TRACE=.scratch/855 trace/records=1",
        ]);
        let env = compare_build_env(&args, "baseline").unwrap();
        let named = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(env, vec![named("IGNIS_FN_FIXED_SLOTS", "0"), named("IGNIS_ROUTING_TRACE", ".scratch/855 trace/records=1")]);
        let ways = compare_ways(&["baseline"], &args).unwrap();
        assert_eq!(ways.iter().map(|w| &w.env).collect::<Vec<_>>(), vec![&env]);
    }

    /// GitHub #886: `qwen4-compare` runs its last build a second way, with
    /// `--speed-options on` after its own words, unless `--exact-only`; a run
    /// of one build runs it both ways.
    #[test]
    fn qwen4_compare_runs_its_last_build_again_with_the_speed_options_on() {
        let args = argv(&["--baseline", "a.exe", "--candidate", "b.exe", "--candidate-arg", "--model-max-context", "--candidate-arg", "4096"]);
        let ways = compare_ways(&["baseline", "candidate"], &args).unwrap();
        let way = |name: &str, build: usize, w: &[&str]| Way { name: name.to_string(), build, env: Vec::new(), words: w.iter().map(|w| w.to_string()).collect() };
        assert_eq!(
            ways,
            vec![
                way("baseline", 0, &[]),
                way("candidate", 1, &["--model-max-context", "4096"]),
                way("candidate-speed-options", 1, &["--model-max-context", "4096", "--speed-options", "on"]),
            ]
        );
        assert_eq!(compare_ways(&["baseline"], &argv(&["--baseline", "a.exe"])).unwrap()[1], way("baseline-speed-options", 0, &["--speed-options", "on"]));
        let exact = compare_ways(&["baseline", "candidate"], &argv(&["--baseline", "a.exe", "--candidate", "b.exe", "--exact-only"])).unwrap();
        assert_eq!(exact.iter().map(|w| w.name.as_str()).collect::<Vec<_>>(), ["baseline", "candidate"]);
    }

    /// GitHub #929: `--solo-widths` starts each build at each width, a build
    /// of its own, its width after its own words, which the server keeps over
    /// the run's; the speed options' way is the last of them.
    #[test]
    fn qwen4_compare_starts_each_build_at_each_solo_width() {
        let args = argv(&["--baseline", "a.exe", "--candidate", "b.exe", "--candidate-arg", "--model-max-context", "--candidate-arg", "4096", "--solo-widths", "2048,8192"]);
        let ways = compare_ways(&["baseline", "candidate"], &args).unwrap();
        let way = |name: &str, build: usize, w: &[&str]| Way { name: name.to_string(), build, env: Vec::new(), words: w.iter().map(|w| w.to_string()).collect() };
        let solo = "--model-prefill-chunk-solo";
        assert_eq!(
            ways,
            vec![
                way("baseline-solo2048", 0, &[solo, "2048"]),
                way("baseline-solo8192", 0, &[solo, "8192"]),
                way("candidate-solo2048", 1, &["--model-max-context", "4096", solo, "2048"]),
                way("candidate-solo8192", 1, &["--model-max-context", "4096", solo, "8192"]),
                way("candidate-solo8192-speed-options", 1, &["--model-max-context", "4096", solo, "8192", "--speed-options", "on"]),
            ]
        );
        assert!(compare_has_speed_options(&ways));
        let auto = compare_ways(&["baseline"], &argv(&["--solo-widths", "auto,4096", "--exact-only"])).unwrap();
        assert_eq!(auto.iter().map(|w| w.name.as_str()).collect::<Vec<_>>(), ["baseline-soloauto", "baseline-solo4096"]);
        assert!(!compare_has_speed_options(&auto), "more ways than builds, none of them with the speed options");
        for refused in ["0", "wide", "2048,"] {
            assert!(compare_ways(&["baseline"], &argv(&["--solo-widths", refused])).unwrap_err().starts_with("--solo-widths "), "{refused}");
        }
    }

    /// GitHub #850: each build loads its own `--<name>-artifact`, else the
    /// run's `--artifact`; a build with neither is refused by both names.
    #[test]
    fn qwen4_compare_gives_each_build_its_own_artifact_or_the_runs() {
        let names = ["baseline", "candidate"];
        let paths = |p: &[&str]| p.iter().map(PathBuf::from).collect::<Vec<_>>();
        let run_and_own = argv(&["--baseline", "a.exe", "--artifact", "t.ignis", "--candidate", "a.exe", "--candidate-artifact", "n.ignis"]);
        assert_eq!(compare_artifacts(&run_and_own, &names), Ok(paths(&["t.ignis", "n.ignis"])));
        let own = argv(&["--baseline-artifact", "t.ignis", "--candidate-artifact", "n.ignis"]);
        assert_eq!(compare_artifacts(&own, &names), Ok(paths(&["t.ignis", "n.ignis"])));
        assert_eq!(compare_artifacts(&argv(&["--artifact", "q.ninfer"]), &names), Ok(paths(&["q.ninfer", "q.ninfer"])));
        let err = compare_artifacts(&argv(&["--candidate-artifact", "n.ignis"]), &names).unwrap_err();
        assert!(err.contains("--baseline-artifact") && err.contains("--artifact"), "{err}");
    }

    #[test]
    fn sampling_options_are_opt_in_and_read_from_the_flags() {
        assert_eq!(sampling_options(&argv(&["--trace", "t"])).unwrap(), None);
        let s = sampling_options(&argv(&["--temperature", "0.6", "--top-p", "0.95", "--top-k", "20", "--sample-seed", "9"]))
            .unwrap()
            .unwrap();
        assert_eq!((s.temperature, s.top_p, s.top_k, s.base_seed), (0.6, 0.95, 20, 9));
        assert!(sampling_options(&argv(&["--temperature", "1"])).is_err());
    }

    /// GitHub #578: `g5`'s `--depths` are K tokens (each times 1024), a
    /// comma-separated list in the order measured, and `--lanes` the
    /// sequences per depth; unset, the gate's three depths at one lane.
    #[test]
    fn g5_reads_its_depths_in_k_tokens_and_its_lanes() {
        let gate = (vec![24_576, 100_352, 200_704], 1);
        assert_eq!(g5_cell_options(&argv(&["--endpoint", "e"])).unwrap(), gate);
        assert_eq!(g5_cell_options(&argv(&["--depths", "64,100", "--lanes", "4"])).unwrap(), (vec![65_536, 102_400], 4));
        assert_eq!(g5_cell_options(&argv(&["--depths", "100, 64"])).unwrap(), (vec![102_400, 65_536], 1));
        assert_eq!(g5_cell_options(&argv(&["--lanes", "8"])).unwrap(), (gate.0, 8));
        for bad in [
            ["--depths", ""],
            ["--depths", "0"],
            ["--depths", "24,,98"],
            ["--depths", "24K"],
            ["--depths", "4194304"],
            ["--lanes", "0"],
            ["--lanes", "two"],
        ] {
            let err = g5_cell_options(&argv(&bad)).unwrap_err();
            assert!(err.contains(&format!("{} {}", bad[0], bad[1])), "{bad:?}: {err}");
        }
    }

    #[test]
    fn replay_fidelity_options_are_opt_in_with_bounded_defaults() {
        assert_eq!(replay_options(&argv(&["--trace", "t"])).unwrap(), (false, None));
        let (as_recorded, retry) = replay_options(&argv(&["--as-recorded", "--retry-engine-full"])).unwrap();
        assert!(as_recorded);
        assert_eq!(retry, Some(RetryPolicy::default()));
        let (_, retry) = replay_options(&argv(&[
            "--retry-engine-full", "--retry-max", "2", "--retry-max-wait", "0.5", "--retry-total-wait", "90",
        ]))
        .unwrap();
        assert_eq!(
            retry,
            Some(RetryPolicy {
                max_retries: 2,
                max_wait: std::time::Duration::from_millis(500),
                total_wait: std::time::Duration::from_secs(90),
            })
        );
    }

    #[test]
    fn a_retry_bound_without_the_retry_switch_or_with_a_bad_value_is_refused() {
        assert!(replay_options(&argv(&["--retry-max", "2"])).is_err());
        assert!(replay_options(&argv(&["--retry-max-wait", "5"])).is_err());
        assert!(replay_options(&argv(&["--retry-engine-full", "--retry-max", "x"])).is_err());
        assert!(replay_options(&argv(&["--retry-engine-full", "--retry-max-wait", "-1"])).is_err());
        assert!(replay_options(&argv(&["--retry-total-wait", "5"])).is_err());
        assert!(replay_options(&argv(&["--retry-engine-full", "--retry-total-wait", "x"])).is_err());
    }

    #[test]
    fn a_wait_too_big_for_a_duration_is_refused_not_a_panic() {
        // `Duration::from_secs_f64` panics on these.
        for huge in ["1e30", "1e300", "inf", "NaN"] {
            for flag in ["--retry-max-wait", "--retry-total-wait"] {
                let err = replay_options(&argv(&["--retry-engine-full", flag, huge])).expect_err(huge);
                assert!(err.contains(flag.trim_start_matches("--")), "{err}");
            }
        }
    }

    #[test]
    fn a_retry_max_wait_past_the_servers_retry_after_range_is_refused() {
        assert!(replay_options(&argv(&["--retry-engine-full", "--retry-max-wait", "60"])).is_ok());
        let err = replay_options(&argv(&["--retry-engine-full", "--retry-max-wait", "61"])).unwrap_err();
        assert!(err.contains("60"), "{err}");
    }

    /// Every subcommand `main` dispatches has its usage line, its name a word
    /// of its own before its flags.
    #[test]
    fn the_usage_text_names_every_subcommand_before_its_flags() {
        let text = usage();
        for name in [
            "replay", "canary", "report", "gate", "record", "oracle", "ttft", "ttft-pool", "small-card", "round-arms", "overtake", "structured", "expert-cache", "qwen4", "g2", "g3",
            "g3-gate", "g4", "g4-gate", "g5", "g5-gate", "g5-equivalence",
            "decisions",
        ] {
            assert!(text.contains(&format!("\n  ignis-bench {name} ")), "no usage line for {name}");
        }
        for line in text.lines().filter(|l| l.starts_with("  ignis-bench ")) {
            let name = line.split_whitespace().nth(1).unwrap_or("");
            assert!(!name.contains("--"), "a subcommand run into its flags: {line}");
        }
        assert!(text.contains("\n  ignis-bench g2 --ours <ignis-record.json> --ref "), "{text}");
    }

    #[test]
    fn the_expert_cache_flags_become_its_run() {
        use ignis_bench::expert_cache::Load;
        let run = expert_cache_options(&argv(&[
            "--load", "32gb", "--server", "s.exe", "--artifact", "a.ninfer", "--corpus", "bank.ids", "--off-only", "--passes", "1",
            "--ttft-cells", "1024,2048", "--itl-p99-max", "1.2", "--server-arg", "--model-host-margin-bytes", "--server-arg", "1G",
        ]))
        .unwrap();
        let o = &run.opts;
        assert_eq!((o.load, o.passes, o.off_only), (Load::Gb32, 1, true));
        assert_eq!(o.small_card.cells, [1024, 2048]);
        assert_eq!(o.thresholds.itl_p99_max, 1.2);
        assert_eq!(o.thresholds.decode_32gb_min, 0.97, "the others keep #781's values");
        assert_eq!(o.server_args, ["--model-host-margin-bytes", "1G"]);
        assert_eq!(o.g3.corpus.as_deref(), Some(Path::new("bank.ids")));
        assert_eq!(o.g3.profile, "rtx5090");
        assert_eq!(o.out, PathBuf::from(".scratch/expert-cache/32gb"));
        assert_eq!((run.port, run.metrics_port), (18787, 19787));

        let sixteen = expert_cache_options(&argv(&["--load", "16gb", "--server", "s.exe", "--artifact", "a.ninfer"])).unwrap();
        assert_eq!((sixteen.opts.passes, sixteen.opts.off_only), (2, false));
        assert_eq!(sixteen.opts.small_card.cells, [8192, 65536]);
        for bad in [
            &["--load", "24gb", "--server", "s", "--artifact", "a"][..],
            &["--load", "32gb", "--server", "s", "--artifact", "a"],
            &["--load", "16gb", "--artifact", "a"],
            &["--load", "16gb", "--server", "s", "--artifact", "a", "--bytes-per-token-max", "0"],
            &["--load", "16gb", "--server", "s", "--artifact", "a", "--port", "70000"],
        ] {
            assert!(expert_cache_options(&argv(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_qwen4_35b_a3b_bench_flags_become_its_run() {
        let run = qwen4_options(&argv(&[
            "--server", "s.exe", "--artifact", "q.ninfer", "--lanes", "1,4", "--chunks", "2048,512", "--decode-16gb-min", "15", "--context-16gb-min",
            "32768", "--server-arg", "--vram-headroom-bytes", "--server-arg", "1G",
        ]))
        .unwrap();
        let o = &run.opts;
        assert_eq!((o.lanes.as_slice(), o.chunks.as_slice()), (&[1, 4][..], &[2048, 512][..]));
        assert_eq!((o.thresholds.decode_16gb_min, o.thresholds.context_16gb_min), (15.0, 32_768));
        assert_eq!(o.thresholds.lanes_gain_min, 1.05, "the others keep theirs");
        assert_eq!(run.server_args, ["--vram-headroom-bytes", "1G"]);
        assert_eq!(o.context, 1_048_576);
        for bad in [
            &["--artifact", "q.ninfer"][..],
            &["--server", "s.exe"],
            &["--server", "s.exe", "--artifact", "q.ninfer", "--lanes", "2,4"],
            &["--server", "s.exe", "--artifact", "q.ninfer", "--lanes", "1,4,2"],
            &["--server", "s.exe", "--artifact", "q.ninfer", "--chunks", "none"],
            &["--server", "s.exe", "--artifact", "q.ninfer", "--lanes-gain-min", "0"],
        ] {
            assert!(qwen4_options(&argv(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_overtake_flags_become_its_options() {
        let o = overtake_options(&argv(&["--endpoint", "http://h:1", "--share", "20", "--long-tokens", "5000", "--entry-gap", "0.5", "--margin", "15"])).unwrap();
        assert_eq!((o.endpoint.as_str(), o.share, o.long_tokens), ("http://h:1", Some(20), 5000));
        assert_eq!(o.entry_gap, std::time::Duration::from_millis(500));
        assert_eq!(o.margin_pct, 15.0);
        let defaults = overtake_options(&argv(&["--endpoint", "http://h:1"])).unwrap();
        assert_eq!((defaults.share, defaults.long_tokens), (None, 120_000));
        for bad in [&["--share", "0"][..], &["--share", "100"], &["--long-tokens", "0"], &["--margin", "-1"]] {
            let mut args = vec!["--endpoint", "http://h:1"];
            args.extend_from_slice(bad);
            assert!(overtake_options(&argv(&args)).is_err(), "{bad:?}");
        }
        assert!(overtake_options(&argv(&[])).is_err());
    }

    #[test]
    fn the_structured_flags_become_its_options() {
        let o = structured_options(&argv(&["--endpoint", "http://h:1", "--label", "mtp", "--repeats", "5", "--neighbours", "0", "--entry-gap", "0.5", "--metrics", "off", "--drafts-kept-floor", "0.7"])).unwrap();
        assert_eq!((o.endpoint.as_str(), o.label.as_deref(), o.repeats, o.neighbours), ("http://h:1", Some("mtp"), 5, 0));
        assert_eq!((o.entry_gap, o.metrics.as_deref(), o.drafts_kept_floor), (std::time::Duration::from_millis(500), Some("off"), 0.7));
        let defaults = structured_options(&argv(&["--endpoint", "http://h:1"])).unwrap();
        assert_eq!((defaults.label, defaults.repeats, defaults.neighbours), (None, 3, 3));
        assert_eq!(defaults.drafts_kept_floor, ignis_bench::structured::DEFAULT_DRAFTS_KEPT_FLOOR);
        for bad in [&["--repeats", "0"][..], &["--neighbours", "x"], &["--answer-tokens", "1"], &["--entry-gap", "-1"], &["--drafts-kept-floor", "2"]] {
            let mut args = vec!["--endpoint", "http://h:1"];
            args.extend_from_slice(bad);
            assert!(structured_options(&argv(&args)).is_err(), "{bad:?}");
        }
        assert!(structured_options(&argv(&[])).is_err());
    }

    #[test]
    fn the_overtake_resends_an_engine_full_bounded_by_the_replays_retry_flags_with_no_switch() {
        use ignis_bench::overtake::Options;
        let defaults = overtake_options(&argv(&["--endpoint", "http://h:1"])).unwrap();
        assert_eq!(defaults.retry, Options::new("http://h:1").retry, "on by default, its own budget");
        let o = overtake_options(&argv(&[
            "--endpoint", "http://h:1", "--retry-max", "4", "--retry-max-wait", "2.5", "--retry-total-wait", "90",
        ]))
        .unwrap();
        assert_eq!(
            o.retry,
            RetryPolicy {
                max_retries: 4,
                max_wait: std::time::Duration::from_millis(2500),
                total_wait: std::time::Duration::from_secs(90)
            }
        );
        let only_count = overtake_options(&argv(&["--endpoint", "http://h:1", "--retry-max", "0"])).unwrap();
        assert_eq!(only_count.retry, RetryPolicy { max_retries: 0, ..defaults.retry }, "0 resends: off");
        for bad in [&["--retry-max", "x"][..], &["--retry-max-wait", "61"], &["--retry-total-wait", "-1"]] {
            let mut args = vec!["--endpoint", "http://h:1"];
            args.extend_from_slice(bad);
            assert!(overtake_options(&argv(&args)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn opt_reads_the_value_following_a_flag() {
        // Flags are spelled `--key` in argv (the `opt`/`require` seam the
        // subcommands parse with).
        let args = argv(&["--trace", "t.jsonl", "--conc", "4", "--label", "ignis"]);
        assert_eq!(opt(&args, "trace").as_deref(), Some("t.jsonl"));
        assert_eq!(opt(&args, "conc").as_deref(), Some("4"));
        assert_eq!(opt(&args, "label").as_deref(), Some("ignis"));
        // An absent flag is `None` (a default applies, or `require` fails).
        assert_eq!(opt(&args, "out"), None);
    }

    #[test]
    fn require_reads_a_present_flag() {
        let args = argv(&["--ours", "a.json", "--ref", "b.json"]);
        assert_eq!(require(&args, "ours").ok().as_deref(), Some("a.json"));
        assert_eq!(require(&args, "ref").ok().as_deref(), Some("b.json"));
    }

    #[test]
    fn require_rejects_an_absent_flag() {
        let args = argv(&["--ours", "a.json"]);
        assert!(require(&args, "ours").is_ok(), "the flag is present");
        assert!(
            require(&args, "ref").is_err(),
            "an absent flag must be rejected (not silently defaulted)"
        );
    }

    #[test]
    fn an_equivalence_side_is_a_live_endpoint_or_a_capture_never_both() {
        let args = argv(&["--spec-on", "http://127.0.0.1:8000", "--spec-off-capture", "off.json"]);
        assert_eq!(
            equivalence_side(&args, "spec-on"),
            Ok(EquivalenceSide::Endpoint("http://127.0.0.1:8000".into()))
        );
        assert_eq!(
            equivalence_side(&args, "spec-off"),
            Ok(EquivalenceSide::Capture("off.json".into()))
        );

        let both = argv(&["--spec-on", "http://x", "--spec-on-capture", "on.json"]);
        let err = equivalence_side(&both, "spec-on").expect_err("both given");
        assert!(err.contains("--spec-on") && err.contains("--spec-on-capture"), "{err}");

        let neither = argv(&["--spec-off", "http://x"]);
        let err = equivalence_side(&neither, "spec-on").expect_err("neither given");
        assert!(err.contains("--spec-on") && err.contains("--spec-on-capture"), "{err}");
    }

    #[test]
    fn a_flag_without_a_value_is_missing() {
        // A trailing `--ref` with no value reads as `None` (the value is
        // missing, not the flag).
        let args = argv(&["--ours", "a.json", "--ref"]);
        assert!(
            opt(&args, "ref").is_none(),
            "a flag at the end of argv has no value"
        );
        assert!(require(&args, "ref").is_err());
    }

    #[test]
    fn the_decisions_flags_become_its_options() {
        use ignis_bench::decisions::{sets::Set, Orders, Setting};
        let o = decisions_options(&argv(&[
            "--endpoint", "http://h:1", "--label", "wording-2", "--sets", "twins,authored", "--undetermined", "hidden",
            "--efforts", "none,low", "--orders", "both", "--share-line", "0.6", "--fixtures", "f",
        ]))
        .unwrap();
        assert_eq!((o.endpoint.as_str(), o.label.as_deref(), o.sets.clone()), ("http://h:1", Some("wording-2"), vec![Set::Twins, Set::Authored]));
        assert_eq!((o.settings.clone(), o.efforts.clone(), o.orders), (vec![Setting::Hidden], vec!["none".to_string(), "low".to_string()], Orders::Both));
        assert_eq!((o.share_line, o.box_iou, o.fixtures.clone()), (0.6, 0.5, std::path::PathBuf::from("f")));
        let defaults = decisions_options(&argv(&["--endpoint", "http://h:1"])).unwrap();
        // GitHub #1021: the pointing scenes and the locate questions are sets by name.
        assert_eq!(decisions_options(&argv(&["--endpoint", "http://h:1", "--sets", "pointing,locate"])).unwrap().sets, vec![Set::Pointing, Set::Locate]);
        assert!(defaults.sets.contains(&Set::Pointing) && defaults.sets.contains(&Set::Locate));
        assert_eq!((defaults.sets.len(), defaults.settings.clone(), defaults.efforts.clone()), (5, Setting::ALL.to_vec(), vec!["none".to_string(), "medium".to_string()]));
        assert_eq!((defaults.orders, defaults.label), (Orders::Declared, None));
        assert_eq!((defaults.temperatures.clone(), defaults.against.clone(), defaults.from.clone()), (Vec::new(), None, None));
        // GitHub #991: temperatures to read the readouts at, a run to read
        // against, and a saved run read again, which needs no endpoint.
        let study = decisions_options(&argv(&["--from", "b.json", "--against", "a.json", "--temperatures", "1,1.5,2"])).unwrap();
        assert_eq!(study.temperatures, vec![1.0, 1.5, 2.0]);
        assert_eq!((study.from, study.against), (Some("b.json".into()), Some("a.json".into())));
        assert_eq!((defaults.move_line, decisions_options(&argv(&["--from", "b.json", "--move-line", "1"])).unwrap().move_line), (0.5, 1.0));
        for bad in [&["--sets", "other"][..], &["--undetermined", "maybe"], &["--orders", "random"], &["--share-line", "1.5"], &["--efforts", ","], &["--temperatures", "0"], &["--temperatures", "warm"], &["--move-line", "-1"]] {
            let mut args = vec!["--endpoint", "http://h:1"];
            args.extend_from_slice(bad);
            assert!(decisions_options(&argv(&args)).is_err(), "{bad:?}");
        }
        assert!(decisions_options(&argv(&[])).is_err());
    }
}