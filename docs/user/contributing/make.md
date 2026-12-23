---
title: "Working with make"
description: "The make targets a developer and an agent use, and how a run is guarded."
sidebar:
  order: 4
---

The `Makefile` wraps all of the above (GNU make and a POSIX `sh` — on Windows,
Git for Windows' `usr\bin` on `PATH`). `make` alone lists every target.

| Target | What it does |
|---|---|
| `make doctor` | Toolchain, rust target, artifact, web deps. |
| `make build` / `make release` | Build the server (CUDA=1 builds the kernel leaf too) / a clean-slate release build. |
| `make dev` | Build, then run in the foreground. |
| `make run` | Run the last build; fails, naming the changed files, if it is stale. |
| `make mock` | `make dev` on the CPU mock: no GPU, no kernel leaf, no artifact. |
| `make start` / `stop` / `restart` / `status` / `logs` | The background server; it outlives the terminal. Log and pid under `.scratch/serve/`. |
| `make redeploy` | Build, and only if it succeeds: stop + start. On Windows the build fails while the server runs, since Windows locks a running exe: `stop`, `build`, `start` instead, each once the one before it succeeded. |
| `make dev-ui` / `run-ui` | Server plus Playground hot reload as one session; Ctrl+C stops both. |
| `make web-dev` / `web-mock` | Vite alone, against a running engine or an in-process fake one. |
| `make smoke` / `canary` | One `/v1/models` + a short completion / the canary suite. |
| `make metrics` | Scrape the metrics listener (on by default; a server started with `METRICS=0` has none). |
| `make test` / `test-all` / `ci` | `cargo test` / plus web typecheck, vitest and the connector skill's script tests / what a CI job runs. |
| `make test-connector` | The connector skill's script tests, `node --test` in `connector/`; Node alone, no `npm`. |
| `make test-machine-local` | The test targets `mk/machine-local-tests.txt` lists, which read a fixture only the owner's machine holds and skip on CI, run for real; once per release, before the tag ([Cutting a release](releases.md)). CPU only, no GPU lock; it ends with the skip lines the tests printed. |
| `make grammar-venv` | The Python venv at `.scratch/grammar-venv` with the independent JSON Schema validator the structured-output tests check every served answer with. Without it those checks are skipped, saying so; CI installs it, and there a missing one fails them. |
| `make gpu-status` / `gpu-guard` / `gpu-profile` | Who holds the card, the GPU lock's holder among it / refuse when it is held / the explicit GPU test profile, whole or only the tests it is given. |
| `make gpu-profile-quick` | The GPU test profile's quick tier: the GPU tests a change's areas need, against `GPU_QUICK_BASE` (`main`), and one served canary per model family; `DRY_RUN=1` prints what it would run. |
| `make gpu-profile-minimal` | The GPU test profile's minimal tier: the canaries, one representative test file per area the change touches and, within a 15-minute budget, the test files it changes: measured, about 30 minutes at most (40 for a change to every area's kernel files), unmeasured files and start-up on top; the same variables. |
| `make target-sweep` | The stale copies of the test and bin executables in the worktree's target (`deps/` under `CARGO_TARGET_DIR` and the triple), deleted: of each unit, every copy but the newest, with its `.pdb` and its other files, and the incremental directories of the units a later compile replaced; one line says the files and directories removed and the GB freed. `DRY_RUN=1` names them and deletes nothing. CPU only, no lock. |
| `make gpu-run CMD="…"` | One sh line under the GPU lock, for GPU work no other target runs (an example run in process, a server started by hand for a bench): waits for the lock up to `GPU_LOCK_WAIT` seconds, runs the guard, then the command as written (`$HOME` reaches sh, not make). |
| `make bench-round-arms ROUND_ARMS_BASELINE=…` | The 27B's decode rounds served, a baseline release `ignis-server` against this tree's, under the GPU lock: the bench starts each leg's server itself, legs mirrored, and prints a table that flags a slower round or a text that differs (`ROUND_ARMS_BATCH`: `drafts15`, `drafts7` or `plain`; [`docs/agents/testing/bench.md`](../../agents/testing/bench.md#the-rounds-served-executable-against-executable-github-778)). |
| `make bench-decisions` | The decisions' scenario against the server `make start` runs: the 144 authored decisions, the entailment set and the twin set (120 questions in pairs over a text or an image, one evidence without the detail that decides the question and the same evidence with it) through `/v1/decide`, one question a request, under `undetermined` `off`, `hidden` and `answer`. It prints how many are right, how the undetermined share separates the twins, how often an answer at each level of confidence is right, and a decision's time; a question the server refuses as not served (a `number` under `hidden` on a model whose tokenizer splits `null`, an effort it refuses) reads "not served". `DECISIONS_LABEL=<name>` names the run, and `DECISIONS_ARGS` passes flags: every question is asked read and reasoned at `medium` (each template's own default effort) unless `--efforts` names others (`--efforts none` reads alone, a run several times shorter), `--orders both` asks every `choice` with its options reversed as well and prints how much the order weighs and what the two orders' average would answer, `--sets` (`authored`, `entailment`, `twins`, and `pointing` and `locate`), `--undetermined` and `--out <file.json>` narrow and keep the run. `pointing` asks rectangles at 1,536, 2,048, 2,560 and 3,072 px as a `point` with no method, by the chain and by the heads, and `locate` asks logs, records and prose at several lengths, present and absent, each once (not under each `undetermined` and effort); the table says which method answered by size and kind, the heads' hits beside the chain's on the same scenes, `found` on the absent questions, each refusal's code and the time of a question, and a kind or method a file does not serve reads `refused <code>`. `--temperatures 1,1.5,2` reads the `noul`, `choice` and `score` answers again at each `model.decision_temperature`, the temperature that fits them best is printed with every run, `--against <earlier.json>` says how far each answer moved from an earlier run's (and how many by more than `--move-line`, 0.5 in log-odds), and `--from <file.json>` reads a kept run again with no server. A model that serves no decision is told so and the run exits 3. The server holds the GPU lock, so the bench takes none ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#the-decisions-table-scripted-github-999)). |
| `make bench-overtake` | The overtake share's scenario against the server `make start` runs: a ~120K-token prompt with an image, a short conversation with one tool call the bench plays itself, two neighbours (one too big to overtake, one short), at share 0 and at the configured one (`OVERTAKE_SHARE=…` names another; changed through `/v1/config` with a reload, then put back as the config file held it, a key it did not hold removed). It prints the times and flags a long prompt slowed beyond the share or a short conversation that did not improve. A request refused `503 engine_full` is resent after its `Retry-After`, as a client resends it, and its time holds the wait (`*` in the table). The server holds the GPU lock, so the bench takes none; for a 16 GB run start the server under the profile (`make start ARGS='--profile rtx-16gb'`) and run the same target ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#the-overtake-share-scripted-github-776)). |
| `make bench-structured` | Structured output's scenario against the server `make start` runs: the same JSON answer asked free and under a `json_schema`, over one prompt, and a tool call free and `strict`, each alone and beside three other requests. It prints tokens per second and per answer, the held answer's rate over the free one's, the sampled tokens the grammar rejected and repaired per 100 tokens, how many answers parse, and the drafts the server made a token and accepted while the measured requests ran, under the drafter the server reports; where the requests beside a held one keep less than half the drafts they keep beside a free one (`--drafts-kept-floor`), it flags the run and exits 2. The server's drafter is the one it was started with, so one run is one start: `make start SPEC=dflash2`, `SPEC=mtp` and `SPEC=off` for each drafter and none, `STRUCTURED_LABEL=<name>` naming the run and `STRUCTURED_ARGS` passing flags (`--repeats`, `--neighbours`, `--out`). A model that does not serve structured output (Flash-Next) is told so and the run exits 3 without a figure. The server holds the GPU lock, so the bench takes none ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#structured-output-scripted-github-1005)). |
| `make bench-expert-cache MODEL=flash-next` | Flash-Next's expert cache levers off and on at `EXPERT_CACHE_LOAD=16gb` (a 16 GB card's budget) or `32gb` (the `rtx5090` profile, MTP at two drafts; `EXPERT_CACHE_CORPUS=<bank.ids>` names the token bank `g3` cuts its prompts from, which `32gb` requires), under the GPU lock: the bench launches the load itself once a pass, switches each arm through `/v1/config` with a reload and reads it back, runs `small-card` (on `32gb` `g3` too) and a greedy capture an arm, and prints a table that flags what misses the spec's thresholds. `EXPERT_CACHE_ARGS=--off-only` runs the off arm alone, on a build with or without the levers, for `ignis-bench expert-cache compare`. Needs about 41 GiB of free host RAM ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#the-expert-cache-levers-scripted-github-787)). |
| `make bench-qwen4-compare MODEL=qwen4-35b-a3b ARTIFACT=… QWEN4_BASELINE=…` | Two builds of the server compared on Qwen4-35B-A3B, under the GPU lock: each started twice for each way of drafting, in mirrored order, with requests of code, JSON, conversation and prose, long prompts, and recorded agent requests at temperature 0 and 1. It prints which build writes faster and answers sooner, with how far apart each build's starts were, where the time of each goes, from the server's own clock and a start under Nsight Systems, the room each load planned for conversations, its KV pool, the host RAM each load pinned, its expert pool among it, and what a short request waits while a 65,536-token prompt is read. `QWEN4_COMPARE_ARGS='--candidate-artifact …'` gives a build an artifact of its own, two files of one model on one server. Without `QWEN4_BASELINE` it measures this tree's build alone. The last build is also started with `--speed-options on`, as a build of its own, and `QWEN4_COMPARE_ARGS=--exact-only` leaves that out; `QWEN4_COMPARE_ARGS=--16gb` runs a 16 GB card's plan (the RTX 5060 Ti 16 GB's budget less its CUDA context plus this host's, at 262,144 tokens on 4 lanes), `--12gb` a 12 GB card's (the RTX 5070's budget, at 262,144 tokens on 4 lanes and a 4,096-token chunk), `--candidate-arg --model-prefill-chunk-solo --candidate-arg auto` runs the candidate at its own solo width where every start pins it to the chunk, `--solo-widths 2048,4096,8192` starts each build at each solo width as a build of its own, the start under Nsight Systems reads a cold 16,384- and 65,536-token prompt alone (`--read-tokens`) and the tables give each read stage by stage (the router, expert management, the expert copies, the QSA indexer and sparse attend, the GDN layers, and the card idle on copies apart from idle with nothing in flight), projected onto the RTX 5060 Ti 16 GB, `--baseline-env IGNIS_<KEY>=<value>` gives one build a measurement switch, and the long prompts are windows of a bank of ignis's own source and docs at one commit, committed with the bench, `QWEN4_COMPARE_ARGS='--prompts synthetic'` taking the filler generator's words instead, with the expert bytes each read moved per prompt token beside the recorded agent requests' ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#two-builds-compared-on-qwen4-35b-a3b-scripted-github-811)). |
| `make bench-qwen4 MODEL=qwen4-35b-a3b ARTIFACT=…` | Qwen4-35B-A3B measured on the card, under the GPU lock: decode and time to first token with speculation off and on, at one lane and at several; a request near its 1,048,576-token context, or the longest the card holds; and a simulated 16 GB card. The bench launches each load itself, with the MTP companion beside the artifact, prints one table and names the profile defaults that follow from it. It starts nothing while another process uses the card, and names that process ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#qwen4-35b-a3b-measured-scripted-github-807)). |
| `make watch CUDA=0` | Rebuild + restart on every Rust change (cargo-watch); `CUDA=1` runs it under the GPU lock. |
| `make clean` / `distclean` | This profile's binary / everything. |

Knobs go on the command line (`make dev CUDA=0 PROFILE=dev`,
`make dev-ui SPEC=off MAX_CONTEXT=40960`) or in an untracked `local.mk`
(`local.mk.example`). `make config` prints what is in force.

One `local.mk` serves the whole clone: the main checkout's, which
`make` in any worktree of it reads too (found through git's common
directory). A worktree's own `local.mk` is read first, and the environment and
the command line win over both, as long as each knob is set with `?=`, as
`local.mk.example` writes them (`IGNIS_QWEN4_DIR ?= D:/models/Qwen4-35B-A3B-ignis`;
a `:=` line would also override the environment). The paths only your machine
knows have no default in the make files: the model directories and fixtures
`local.mk.example` lists (`IGNIS_FLASH_NEXT_DIR`, `IGNIS_IMAGE_ARTIFACT`,
`IGNIS_QWEN4_DIR`, ...) and `IGNIS_NINJA_DIR`, where `kernel/build.ps1` finds
`ninja.exe` when it is not on `PATH`. Each one set is exported to every recipe,
where the machine-local tests and the examples read it; one left unset is not
(below: what a test then does). A target that starts a model
whose artifact is a path nobody set (`make start MODEL=flash-next` with no
`IGNIS_FLASH_NEXT_DIR`) fails at once, naming the variable and
`local.mk.example`, before any build. `make local-env-selftest` tests the
lookup, the exports and the refusals in a throwaway repository.

No test, example or tool keeps a path of its own to fall back on: each reads
its model, artifact or fixture from its variable alone, so one left unset
names no file, and the test skips, or fails under the GPU profile.
`local.mk.example` lists every variable a test reads, and `cargo test` fails
on a source that names one machine's path (`crates/server/tests/server_cpu/machine_paths.rs`).
`make gpu-profile` first checks that the variables its tests read
(`mk/gpu-profile-paths.txt`) are set, and otherwise ends naming them, before
it builds or takes the GPU lock.

The GPU profile (`gpu-profile`, `gpu-profile-quick`,
`gpu-profile-minimal`) also checks the machine just before it takes the GPU
lock: tests that load Flash-Next through the server need its experts and the
rest of its load in available RAM, about 37 to 41 GiB with the 4 GiB the load
leaves free, and the KV-disk tests need their 8 GiB tier and 10 GiB more free
on the volume `IGNIS_KV_DISK_TEST_DIR` names (the worktree's when unset).
`mk/gpu-tests.txt` says which test files need what. When the machine has less
now, the run ends there, naming each test file that would fail and by how
much: close what holds the memory or free the disk, and run again.
`RUN_SHORT=1` runs it anyway, and those files fail. `DRY_RUN=1` prints the
same verdict.

The GPU profile also deletes the stale copies of the test
executables its builds relinked: cargo never deletes an old artifact, so after
`main` moves under a warm worktree each test executable's old copy stays in
the target's `deps/` beside the new one, with its `.pdb`, and the target
doubles (about 150 to 310 GB, measured). On Windows it happens after the
builds, before the lock, and the copies its builds reported stay; on Linux when
the run ends, the newest copy of each kept. The stale units' incremental
directories go too: cargo keeps one per unit hash forever (61.5
GB of a warm target's, measured, beside 6.5 GB of live executables), and a
directory taken wrongly only costs its crate one compile without the cache.
One line says how many files and directories went and how many GB were
freed. `KEEP_STALE=1` keeps them. `make target-sweep`
does it by hand (`DRY_RUN=1` first, to see what would go). A copy of the same
test under another hash counts as stale whatever built it: it relinks at the
next run that needs it.

The GPU profile builds with `CARGO_INCREMENTAL=0`, unless your
environment sets `CARGO_INCREMENTAL`, whose value it keeps: a profile's build
is one-shot, so cargo's incremental state buys it nothing, and a GPU
worktree's grew to about 180 GB and filled the disk.

`make MODEL=flash-next` serves Qwen3.8-Flash-Next from its container in the
directory `IGNIS_FLASH_NEXT_DIR` names (`ARTIFACT` names another).
`make MODEL=image` serves the [image model](../api/images.md) from the
artifact `IGNIS_IMAGE_ARTIFACT` names (`ARTIFACT` names another) as
`ignis-image-2.1-turbo`. It has no context, lanes, prefill
chunk, speculation, KV format or vision, so `make` passes none of those flags;
the settings every model shares (`BIND`, `API_KEY`, `IDLE_UNLOAD`, ...) apply as
before. `make config MODEL=image` prints the server command.

`make MODEL=qwen4-35b-a3b ARTIFACT=<path>` serves
[Qwen4-35B-A3B](../concepts/models-and-artifacts.md#qwen4-35b-a3b) from that
artifact, with the server's defaults: the profile's own for this model
([`rtx5090`](../concepts/profiles.md#rtx5090)).

With `CUDA=1` the server starts with the 27B's context left to the profile
(`MAX_CONTEXT` empty: 1,048,576 tokens under `rtx5090`, adapted down to what the
card has free, [Adaptation](../configuration/index.md)) and the server's `auto` rope scaling
(`yarn:4` there, the table that stretches the checkpoint's trained 262,144
positions to the context; `MAX_CONTEXT=524288` names a context, `yarn:2`, that
never adapts; the gate legs ran at `MAX_CONTEXT=262144 ROPE_SCALING=none`) --
`KV_FORMAT=hq-e8-2b`,
`SPEC=dflash2` with
`DRAFT_TOKENS` empty (the server's: the card's profile gives the window, 15 on the RTX 5090, 7 elsewhere), `PREFILL_CHUNK` empty (the server's: the `rtx5090` profile's 2048), `PREFILL_CHUNK_SOLO` empty (the server's `auto`, [the solo width](../configuration/context-and-speculation.md#the-solo-width)), `KV_HOST_POOL_BYTES=8G` (the 27B's; Flash-Next's own arena
is `FN_KV_HOST_POOL_BYTES=2G`, passed on every start so a switch to it gets it
too). `REQUEST_TIMEOUT` and `STREAM_TIMEOUT` are empty: the server's 2400 s
deadlines ([Deadlines](../api/deadlines.md)). `HOST_MARGIN_BYTES` sets Flash-Next's host
margin (empty: the server's 4G).
`KV_DISK_BYTES` and `KV_DISK_PATH` set [KV-disk](../configuration/kv-disk.md) (`make config`
prints its budget and directory). `SPEC=off` turns
speculation off (`SPEC=` leaves it to the server, and the `rtx5090` profile
speculates with dflash2). `VISION=1` loads the vision tower, `VISION=0`
leaves it out over a profile that loads it (`--vision-enabled false`), and an empty
`VISION` leaves it to the profile: every built-in profile loads it for the 27B
and leaves it out on Flash-Next, where `VISION=1` loads its vision companion's
tower, and `rtx5090` loads Qwen4-35B-A3B's too ([Vision](../configuration/vision.md)). `VISION_MAX_TOKENS` is passed whenever
it is set, and a start with vision off for every model refuses it;
with an empty `VISION` under a built-in profile it applies to the models whose vision the profile turns on, and the start's
`ignis.config.vision_options` line says so; `UNCENSORED=1` loads
[the uncensored variant](../guides/uncensored.md) in place of the default
image, served as `qwen3.8-27b-abliterated`; `ROPE_SCALING=yarn:4` pins the
factor (empty is `auto`, from `MAX_CONTEXT`; `none` keeps the trained table); the metrics listener is on (`METRICS=0` starts without it); `API_KEY=` and `EXPOSE=` set
the access flags; `IDLE_UNLOAD=<secs>` sets [idle unload](../api/idle-unload.md)
(`IDLE_UNLOAD=0` for a measurement); `LOOP_GUARD=off` turns the reasoning
loop guard off (the server's default rewinds a loop; a measurement passes
`off`, as the A/B and TTFT session scripts do); `ARGS='…'` passes anything
verbatim.

A CUDA `run` or `start` first runs a GPU guard (the preflight plus a check for
other Ignis GPU work), skippable with `GPU_CHECK=0`.

The card also has a GPU lock: one per card, a record that names its
holder (pid, worktree, command, since when), in `%ProgramData%\ignis\gpu-lock\`
on Windows and `/tmp/ignis-gpu-lock/` on Linux (`IGNIS_GPU_LOCK_DIR` moves it).
A CUDA `start`, `run` or `run-ui` takes it before the server starts and hands it
to the server, which holds it until it exits; `stop` frees it, and so does a
start that fails. `make watch CUDA=1` holds it for cargo-watch, which restarts
the server, until it exits. A lock someone else holds refuses the start at
once, naming the holder, and `GPU_CHECK=0` does not skip it; the guard refuses
for it too. On Windows the guard of a start runs once the start holds the lock.
`make kernel-test`, `make gpu-run` and the GPU profile wait for the lock
instead, up to `GPU_LOCK_WAIT` seconds (900), then fail naming the holder.
A holder that has exited, or whose pid now names another process, holds
nothing. `make gpu-status` names the holder, and `make gpu-lock-selftest`
tests the lock and the scripts around it on stand-ins, with no card.

`start`, like `run`, launches the last build and refuses a stale one, naming
the files changed since: `make build` is the fix. It rewrites
`ignis-server.log` and its `.err` in `.scratch/serve/`, so before restarting a
server whose log holds an incident, copy both out. A script runs `make start`
with its output sent to a file (`make start > file 2>&1` from bash): the
server inherits a pipe (`| Tee-Object`, `| tail`) and holds it open for as long
as it runs.

On Linux `start`, `stop` and `status` run `mk/linux/server.py` (Python 3,
`PYTHON`). `start` refuses while the server it recorded is alive or something
already listens on `BIND`, waits for `/ready` rather than `/v1/models`, and
stops the server again if it is not ready within `READY_TIMEOUT`, where Windows
leaves it running. It keeps the previous log and `.err` beside the new ones,
with a timestamp suffix, instead of rewriting them, and does not repeat a
generated API key or public URL on the console: they are in the log. `stop`
sends SIGTERM and waits up to 30 seconds; `FORCE=1` also stops your other
`ignis-server` processes. `dev-ui` / `run-ui` run `mk/linux/devui.py`, which
refuses, waits and keeps the logs as `start` does, but repeats a generated API
key and public URL on the console, as Windows does. However the session ends
(Ctrl+C, Vite exiting, the terminal closed, make killed, even with `kill -9`),
the server gets SIGTERM, its graceful shutdown, and is killed if it still runs
20 seconds later; a second Ctrl+C ends it at once. `gpu-profile` runs
`scripts/gpu-profile.sh` on Linux and `scripts/gpu-profile.ps1` on Windows:
the same three stages, the same marker, the same exit codes. Its switches go
in `GPU_PROFILE_ARGS`: `-SkipKernelBuild`, `-SkipCargoTests` and
`-ThresholdMiB 4096` on Windows, `--skip-kernel-build`, `--skip-cargo-tests`
and `--threshold-mib 4096` on Linux. `-Test a_test,b_test` on
Windows and `--test a_test --test b_test` on Linux run only those `#[ignore]`d
tests, each alone, under the lock, the preflight and the marker
(`make gpu-profile GPU_PROFILE_ARGS='-Test a_test,b_test'`); a name that is no
ignored test fails the run before any test runs. On Windows the profile builds
everything it will run before it takes the lock, `-Test` builds only the test
files that define the named tests, and the run ends with each test binary's
time and model loads beside the stages'. The Linux script has had no run on a real
card yet, only its selftest on stand-ins (`mk/linux/gpu-profile-selftest.sh`).

`make gpu-profile-quick` runs the profile's quick tier: the GPU
test files `mk/gpu-tests.txt` lists as `quick` whose areas the diff touches,
the diff taken against the merge base of `GPU_QUICK_BASE` (`main`) and `HEAD`
with the working tree's changes and untracked files, one served canary per
model family whatever the diff, and the leaf's op tests (CTest) of the kernel
areas it touches, none when `kernel/` is untouched. An exhaustive file whose
own environment switches can keep one run of each code path (`narrow` in the
manifest) runs narrowed, under those switches, and the dry run says what that
leaves out; the other exhaustive files, and every one whole, run only in
`make gpu-profile`. `GPU_QUICK_SKIP=a_gpu,b_gpu` leaves out test files
a gate already ran on the same tree, by binary name or path. `DRY_RUN=1` prints
the plan, each file with the reason it runs, and the commands, then leaves
before any build, the lock and the card:

```sh
make gpu-profile-quick DRY_RUN=1
make gpu-profile-quick GPU_QUICK_BASE=866-integration GPU_QUICK_SKIP=hq_canary_gpu
```

It runs as the profile does, builds before the lock on Windows, then the lock,
the preflight and the marker, the switches of `GPU_PROFILE_ARGS` included. On
Linux the script's `--quick` runs the same plan, building under the lock as the
whole profile does there.

`make gpu-profile-minimal` runs the minimal tier, with the same
variables and dry run: the canaries, the one representative file the manifest
names for each area the diff touches (every area's, for a change to the
engine's shared core), the test files the diff changes, and of the op tests
only the touched kernel areas' or a small smoke set. The changed test files go
in shortest first while their measured times stay within a budget, 15 minutes;
the rest are left to the quick tier, and the plan names them. Measured, the
tier takes about 30 minutes at most, up to about 40 for a change to every
area's kernel files, whose op tests have no budget; unmeasured files and
start-up come on top. A small GPU change landing on `main` runs the minimal
tier, a spec's end gate the quick tier, a minor release (x.y.0) the whole
profile. A ticket inside a spec runs no tier: only its own GPU tests, and only
when it needs the card.

The Qwen4-35B-A3B tests and examples find the model in the directory
`IGNIS_QWEN4_DIR` names, which `make` exports to every recipe (set in
`local.mk`); a test run outside `make` sets it, or its Qwen4-35B-A3B
tests skip, and fail under the profile, naming it.

A change to the `Makefile` starts from
[ADR 0027](../../adr/0027-make-as-the-dev-entrypoint.md), the decision that
made `make` the entry point.
