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
| `make gpu-run CMD="…"` | One sh line under the GPU lock, for GPU work no other target runs (an example run in process, a server started by hand for a bench): waits for the lock up to `GPU_LOCK_WAIT` seconds, runs the guard, then the command as written (`$HOME` reaches sh, not make). |
| `make bench-round-arms ROUND_ARMS_BASELINE=…` | The 27B's decode rounds served, a baseline release `ignis-server` against this tree's, under the GPU lock: the bench starts each leg's server itself, legs mirrored, and prints a table that flags a slower round or a text that differs (`ROUND_ARMS_BATCH`: `drafts15`, `drafts7` or `plain`; [`docs/agents/testing/bench.md`](../../agents/testing/bench.md#the-rounds-served-executable-against-executable-github-778)). |
| `make bench-overtake` | The overtake share's scenario (needs the share, from 0.11.3) against the server `make start` runs: a ~120K-token prompt with an image, a short conversation with one tool call the bench plays itself, two neighbours (one too big to overtake, one short), at share 0 and at the configured one (`OVERTAKE_SHARE=…` names another; changed through `/v1/config` with a reload, then put back as the config file held it, a key it did not hold removed). It prints the times and flags a long prompt slowed beyond the share or a short conversation that did not improve. A request refused `503 engine_full` is resent after its `Retry-After`, as a client resends it, and its time holds the wait (`*` in the table). The server holds the GPU lock, so the bench takes none; for a 16 GB run start the server under the profile (`make start ARGS='--profile rtx-16gb'`) and run the same target ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#the-overtake-share-scripted-github-776)). |
| `make bench-expert-cache MODEL=flash-next` | Flash-Next's expert cache levers (from 0.11.3) off and on at `EXPERT_CACHE_LOAD=16gb` (a 16 GB card's budget) or `32gb` (the `rtx5090` profile, MTP at two drafts; `EXPERT_CACHE_CORPUS=<bank.ids>` names the token bank `g3` cuts its prompts from, which `32gb` requires), under the GPU lock: the bench launches the load itself once a pass, switches each arm through `/v1/config` with a reload and reads it back, runs `small-card` (on `32gb` `g3` too) and a greedy capture an arm, and prints a table that flags what misses the spec's thresholds. `EXPERT_CACHE_ARGS=--off-only` runs the off arm alone, on a build with or without the levers, for `ignis-bench expert-cache compare`. Needs about 41 GiB of free host RAM ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#the-expert-cache-levers-scripted-github-787)). |
| `make bench-qwen4-compare MODEL=qwen4-35b-a3b ARTIFACT=… QWEN4_BASELINE=…` | Two builds of the server compared on Qwen4-35B-A3B, under the GPU lock: each started twice for each way of drafting, in mirrored order, with requests of code, JSON, conversation and prose, long prompts, and recorded agent requests at temperature 0 and 1. It prints which build writes faster and answers sooner, with how far apart each build's starts were, and where the time of each goes, from the server's own clock and a start under Nsight Systems. Without `QWEN4_BASELINE` it measures this tree's build alone. From 0.11.3 the last build is also started with `--speed-options on`, as a build of its own, and `QWEN4_COMPARE_ARGS=--exact-only` leaves that out; `QWEN4_COMPARE_ARGS=--16gb` simulates a 16 GB card ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#two-builds-compared-on-qwen4-35b-a3b-scripted-github-811)). |
| `make bench-qwen4 MODEL=qwen4-35b-a3b ARTIFACT=…` | Qwen4-35B-A3B (from 0.11.3) measured on the card, under the GPU lock: decode and time to first token with speculation off and on, at one lane and at several; a request near its 1,048,576-token context, or the longest the card holds; and a simulated 16 GB card. The bench launches each load itself, with the MTP companion beside the artifact, prints one table and names the profile defaults that follow from it. It starts nothing while another process uses the card, and names that process ([`docs/agents/testing/bench.md`](../../agents/testing/bench.md#qwen4-35b-a3b-measured-scripted-github-807)). |
| `make watch CUDA=0` | Rebuild + restart on every Rust change (cargo-watch); `CUDA=1` runs it under the GPU lock. |
| `make clean` / `distclean` | This profile's binary / everything. |

Knobs go on the command line (`make dev CUDA=0 PROFILE=dev`,
`make dev-ui SPEC=off MAX_CONTEXT=40960`) or in an untracked `local.mk`
(`local.mk.example`). `make config` prints what is in force.

From 0.11.3 one `local.mk` serves the whole clone: the main checkout's, which
`make` in any worktree of it reads too (found through git's common
directory). A worktree's own `local.mk` is read first, and the environment and
the command line win over both, as long as each knob is set with `?=`, as
`local.mk.example` writes them (`IGNIS_QWEN4_DIR ?= D:/models/Qwen4-35B-A3B-ignis`;
a `:=` line would also override the environment). The paths only your machine
knows have no default in the make files: the model directories and fixtures
`local.mk.example` lists (`IGNIS_FLASH_NEXT_DIR`, `IGNIS_IMAGE_ARTIFACT`,
`IGNIS_QWEN4_DIR`, ...) and `IGNIS_NINJA_DIR`, where `kernel/build.ps1` finds
`ninja.exe` when it is not on `PATH`. Each one set is exported to every recipe,
where the machine-local tests and the examples read it; one left unset is not,
and a test that reads it falls back on its own. A target that starts a model
whose artifact is a path nobody set (`make start MODEL=flash-next` with no
`IGNIS_FLASH_NEXT_DIR`) fails at once, naming the variable and
`local.mk.example`, before any build. `make local-env-selftest` tests the
lookup, the exports and the refusals in a throwaway repository.

On Windows, from 0.11.3, `make` gives every recipe one compiler environment:
the MSVC developer environment `vcvars64.bat` sets, imported once per tree into
`.scratch/msvc-env.mk` (`VCVARS=<path>` names another `vcvars64.bat`) and
exported from it. Two of its variables, `VCINSTALLDIR` and
`VSCMD_ARG_TGT_ARCH`, are in the build fingerprints of the C dependencies
(`onig_sys`, `esaxx-rs`, `ring`), so a cargo run with them and one without
rebuild each other's builds, and everything above them. Under `make`, `build`,
`test`, `check`, the GPU profile and `gpu-run` all have them, and
`kernel/build.ps1` uses them instead of importing its own. A cargo command you
run by hand has your shell's environment: from a plain shell it rebuilds those
dependencies after a `make` run in the same target directory, and `make`
rebuilds them after it. A Visual Studio update that removes the toolset the
import names makes the next `make` import again; deleting the file does too.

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
tower, and `rtx5090` loads Qwen4-35B-A3B's too, from 0.11.3
([Vision](../configuration/vision.md)). `VISION_MAX_TOKENS` is passed whenever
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
ignored test fails the run before any test runs. From 0.11.3, on Windows the profile builds
everything it will run before it takes the lock, `-Test` builds only the test
files that define the named tests, and the run ends with each test binary's
time and model loads beside the stages'. The Linux script has had no run on a real
card yet, only its selftest on stand-ins (`mk/linux/gpu-profile-selftest.sh`).
The Qwen4-35B-A3B tests and examples find the model in the directory
`IGNIS_QWEN4_DIR` names, which `make` exports to every recipe (set in
`local.mk`); a test run outside `make` sets it, or its Qwen4-35B-A3B
tests skip, and fail under the profile, naming it.

A change to the `Makefile` starts from
[ADR 0027](../../adr/0027-make-as-the-dev-entrypoint.md), the decision that
made `make` the entry point.
