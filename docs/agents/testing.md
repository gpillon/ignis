# Testing

How changes to this repo are verified. One rule governs everything
below: every code change ships with a test, and a task is not complete
until the test suite is green.

## The gate

A test runs on CI whenever CI can run it. The owner's machine runs only what
CI cannot have (the card, private data, artifacts too large for a runner,
timing runs), each class at its one moment: the GPU profile before `main`
moves on a change that touches the GPU, the machine-local targets at a
release, the speech legs by hand, the Flash-Next artifact's expert hash after
each conversion or pack of it. A new test that needs a fixture from the
owner's machine first asks whether a small committed fixture would let CI run
it.

- While working, run only the change's own tests: Rust ones through
  `cargo test`'s filter (`cargo test -p <crate> --test <crate>_cpu
  <file>::<name>` for a file of a crate's CPU suite, `--test <file> <name>`
  for a file of its own, "Where tests live" below), GPU
  ones through the profile's single-test mode (below). The whole suite runs
  once, at the end, on CI: push the branch as `ci/<n>`, which needs no OK
  (`docs/agents/orchestrated-builds.md` for a spec's build).
- `cargo test` from the workspace root — every crate under `crates/`
  (`artifact`, `bench`, `core`, `gpu-plan`, `grammar`, `logging`, `runtime`,
  `server`, `speech`, `vendor`). CI runs exactly this on
  Linux, on arm64 Linux (#965: the only leg that compiles and runs the speech
  model's NEON kernels) and on Windows, in four shards per host that together run every test
  target once (`mk/test-shard.sh`, `make test-shard-selftest`). Beside them
  the `network` job runs, on Linux, the one `#[ignore]`d test that needs only
  the network: the speech catalog's smallest entry downloaded from Hugging
  Face and checked against its pins (`crates/server/tests/speech_catalog_hf.rs`,
  #709). Nothing is published until every leg and that job are green; the
  release builds run beside them (`.github/workflows/release.yml`, ADR 0032). That is
  possible only because the default suite is CPU-only; everything below about
  the GPU profile stays on the machine with the 5090.
- Machine-local smoke tests skip gracefully when their fixture is
  absent (e.g. `crates/artifact/tests/real_artifact.rs` needs the
  artifact `IGNIS_ARTIFACT_27B` names). A skip counts as green; a failure does not. So
  on CI they are green and never run: they run for real once per release,
  on the owner's machine before the tag, through `make test-machine-local`
  (`docs/user/contributing/releases.md`), not at the end of a change. Their
  files are listed in `mk/machine-local-tests.txt`, and
  `crates/server/tests/server_cpu/machine_local_tests.rs` fails on a test file
  that is not `cuda`-gated, prints a skip, and is neither listed nor exempt
  with its reason (#709).
- **Exception — compute work: a skip is never green.** For anything on the
  forward pass (the kernel leaf, the step ABI, the program), a test that
  self-skips on a busy GPU or on a kernel error proves nothing; that pattern
  is what let a broken forward stay green for two tickets
  (`records-2026-11-27:docs/archive/REVIEW-2026-09-05.md` §4.1). Those tests belong to the explicit
  **GPU profile** (below), which requires the GPU free and *fails* on any
  kernel error, busy GPU, or missing fixture. The default `cargo test` stays
  CPU-only (GitHub #38).
- Kernel work (`kernel/`, CUDA) is not exercised by `cargo test`: build and
  run the leaf's own op-test executable (CTest) with `kernel/build.ps1 -Test`,
  and verify end to end through the GPU profile. On a card below compute
  capability 12.0, with a build that covers it (`IGNIS_CUDA_ARCHITECTURES`,
  #456), run CTest as `ctest -LE sm120a-only`: the tests that label leaves out
  exercise the kernels only the sm_120a set holds, and fail there by design.
  `ignis_kernel_gdn_gating_proj_tests` runs cooperative schedules sized for
  the RTX 5090's 170 SMs. Where a card cannot hold a route's own schedule
  resident (fewer SMs, or an sm_86 build's fewer CTAs per SM) the planner
  runs a fallback: the largest smaller split the card holds, unsplit when
  none fits, the composed route for the 27B's fused norm/control cases
  (#478, #602, portability patches under ADR 0077). The test runs its case
  list at the card's own SM count, then under a test-only cap on the SM count
  the planner reads, 84 (the RTX 5080) and 36 (the RTX 5060 Ti), each below
  the card's own, so the 5090 runs a smaller card's routes; every line of a
  pass names its SM count (`[170 SMs]`, `[cap 84 SMs]`), and a `FALLBACK`
  line names each case the planner runs on a fallback, the route's schedule
  and the one it runs. An unsplit fallback is held to that route's own error
  criterion, derived in the test's comment, three times the split-K one; a
  `capacity` line gives each interval's workspace capacity and the widest
  single call, which it must equal. Its `budget` lines give each
  cooperative kernel's CTAs per SM; on compute capability 12.0 it fails if
  one is not the value the planner was tuned on, and on the 5090 if a case
  falls back with no cap. The one kernel-adjacent thing
  `cargo test` *does* check is the vendored subtree's integrity
  (`crates/vendor`): a vendored file edited without a recorded patch turns the
  workspace red (ADR 0010, `kernel/vendor/VENDOR.md`).
- Playground work (`web/`, ADR 0026) is not exercised by `cargo test`
  either: its logic lives in pure modules with vitest tests, so a change
  there also needs `npm --prefix web test` and `npm --prefix web run build`
  (the typecheck) green — `make test-web web-build`. `cargo test` covers only the server's `/ui` routes.
- The connector's skill (`connector/ignis`, spec #656) is not exercised by
  `cargo test` either: its Node scripts have `node --test` tests in
  `connector/`, with no dependencies, so a change there also needs
  `make test-connector` (`cd connector && node --test`) green. `make test-all`
  runs it, and CI runs it beside the Playground's tests. `cargo test` covers
  the archive the server packs of the folder and the route that serves it.
- A `--features cuda` build rebuilds the leaf for you.
  `crates/artifact/build.rs` watches every file under `kernel/src`,
  `kernel/include`, `kernel/tests`, `kernel/vendor/src` and
  `kernel/vendor/include` (plus `CMakeLists.txt` and `build.ps1`) and runs
  `kernel/build.ps1` whenever one changes; a build with nothing to do costs
  a few seconds. It passes `-ArchivesOnly` (`--archives-only` to
  `build.sh`), so a cargo build compiles the two archives the link uses and
  none of the CTest executables (#460); a hand run of the script, `-Test`
  and `make kernel-test` build the whole project, tests included. The first
  CTest run after a cargo-only build therefore compiles the test
  executables once. Do not trust a binary built any other way to carry your
  kernel change: until GitHub #94 that script rebuilt only when
  `kernel/build/*.lib` was *missing*, so an edited `.cu` was linked from
  the previous archive with every test around it still green. That is what
  invalidated the first G2 gate run (#93).

## The GPU test profile (ADR 0006, GitHub #38)

Two engines cannot share the RTX 5090 — a single engine's footprint already
takes ~28 GB of the 32 GB card (ADR 0006), so one of them holds it at a
time: an ignis server, a GPU test, or the engine that serves a local coding
agent its model ([who holds the card](#who-holds-the-card)). So every GPU-touching Rust test
is `#[ignore]`d and runs only when asked for explicitly: `cargo test` never
touches the GPU on its own.

A GPU test decides what a busy GPU, a kernel error, or a missing fixture
means by asking [`ignis_core::gpu_profile`] — never by returning early on
its own:

- **Outside the profile** (`IGNIS_GPU_PROFILE` unset): those conditions
  print `SKIP: ...` and the test returns — a quick local check on a card
  something else holds.
- **Under the profile** (`IGNIS_GPU_PROFILE=1`): the *same* conditions are
  hard failures (`panic!`), never a skip. This is the only mode whose green
  result counts for a gate.

Use it as `gpu_profile::check_rc(rc, "ignis_<op>")` for a kernel return
code, `check_compute_err(&e, "...")` for a `ComputeError`, and
`skip_or_fail("...")` for a missing fixture or an absent GPU. Its own unit
tests (in `crates/core/src/gpu_profile.rs`) pin the skip/fail decision on
CPU with an injected rc — no GPU needed, so they run in the default suite.

GPU-gated Rust tests use the `cuda` feature and `#[ignore]`: P1-21's
`gqa_layer_gpu` checks the BF16 exception and NVFP4 GQA layers against the
f64 oracle. They must use the helper above rather than reinventing a
self-skip. The GPU-side coverage also includes the kernel leaf's own op-test
executable (`kernel/build.ps1 -Test`), which the same runbook applies to.

A 27B GPU test that holds a recorded number or text names its exception
weights (ADR 0065). A direct bind keeps the engine's `bf16` unless it names
FP8, but a config resolved through `config::resolve` or `resolve_with` reads
an injected RTX 5090, where `model.exception_weights: auto` is `fp8`; such a
test passes `--model-exception-weights`, as the decide sets' arms do. A
trellis artifact holds no BF16 exception tensor, so there the setting moves
nothing.

### Running the profile: `scripts/gpu-profile.ps1`

ADR 0006 calls the guard "a preflight check in the `bench`/test harness",
not a script a developer must remember to run standalone. So the profile
takes **two** things, not one: `IGNIS_GPU_PROFILE=1` *and* a preflight pass
on record. `scripts/gpu-preflight.ps1` writes a marker file
(`$env:TEMP\ignis-gpu-preflight.ok`) when it passes and clears it when it
refuses; `active()` reads that marker and **panics** if the variable is set
without a recent one. Setting the variable by hand therefore fails loudly
instead of running un-preflighted while another engine may hold the card.

`crates/core` has no FFI and no GPU access of its own (GitHub #39 removed
the flat C-ABI surface), so the GPU is inspected by the script and the
verdict is carried across to Rust by that marker.

`scripts/gpu-profile.ps1` is the entry point that ties it together: it runs
the preflight, and only on a pass sets `IGNIS_GPU_PROFILE=1` and runs the
GPU-gated work. It consumes the marker — both it and
the env var are cleared before the script exits, pass or fail — so one
preflight authorizes exactly one run. A pass also ages out 30 minutes after
its last stamp: a GPU test under the profile restamps the marker (at most once
a minute), so a profile of several hours stays authorized, and a run killed
before it could clean up loses its pass 30 minutes after its last test
(GitHub #517).
**This script is the normal, documented way to run the GPU profile.**

**The GPU lock** (GitHub #707, ADR 0006) sits beside the marker and the
process check: one lock per card, a record naming its holder (the pid and the
process's start time, the worktree, the command, since when), kept in
`%ProgramData%\ignis\gpu-lock\` on Windows and `/tmp/ignis-gpu-lock/` on Linux
(`IGNIS_GPU_LOCK_DIR` moves it, as the selftests do). A holder that has
exited, or whose pid now names another process, holds nothing, so a run killed
before it could clean up leaves no lock behind. Every way onto the card takes
it: the profile script for its whole run, `make start`, `run` and `run-ui` for
the server they start (handed to the server's pid; `make stop` or a failed
start frees it), `make watch CUDA=1` for its cargo-watch, `make kernel-test`
and `make gpu-run`; the Windows profile script takes it once its builds are
done (below). `make start`, `make watch` and `make gpu-guard` refuse at
once while someone else holds it, naming the holder; the profile,
`make kernel-test` and `make gpu-run` wait for it up to `GPU_LOCK_WAIT` seconds
(900; the script's `-WaitSeconds` / `--wait-seconds`), then fail naming it.
The profile waits before its preflight, so a waiting run never touches a
marker another run owns; on Windows a start runs its guard once it holds the
lock, since the guard's preflight writes and clears that marker too.
`GPU_CHECK=0` skips the guard, never the lock. The marker stays:
`ignis_core::gpu_profile` reads it, and a worktree on an older commit knows
only the marker and the process check. `make gpu-lock-selftest` tests the lock
and the scripts around it on stand-ins.

**One test or a few: the single-test mode.** `-Test a_test,b_test` on Windows
(the names separated by commas, one argument, as `-File` and make pass it) or
`--test a_test --test b_test` on Linux runs only those `#[ignore]`d tests, in
place of the three stages: each alone, with stage 3's flags, under the profile
(the lock, the preflight and the marker as for a full run), its wall time
reported like a stage's. A name is the test's full name as
`cargo test -- --list --ignored` prints it; one that names no ignored test
fails the run before any test runs, since cargo would pass it with no test run.
It is how an implementer runs its own ticket's GPU tests red before green
(`make gpu-profile GPU_PROFILE_ARGS='-Test a_test,b_test'`). On Windows it
builds, lists and runs each name only in the test targets whose sources define
it (`fn <name>` in a crate's `tests/<file>.rs`, or `--lib` for its `src/`), one
cargo run per package with `-p <package> --features cuda`, so one test builds
its own binary, not the workspace's (#710); a name found nowhere, or in a
binary's source or a crate without the `cuda` feature, builds the workspace as
before, and the listing decides either way. The builds run before the lock, the
listing under it, as the runs: it starts the test binaries, whose `*_gpu-*`
names the GPU guard refuses on.

**The builds come first, before the lock** (Windows, #710): the kernel leaf
with its op tests' executables (`kernel leaf build`), then every test binary
the stages start (`cargo test build`: the CPU oracle's and the sweep's,
`--no-run`), each timed as a stage, then the CPU oracle's name check; only then
the lock, the preflight and the three stages below, which build nothing. On
#767's run of 2026-12-03 the sweep's build was 14 min of the run's time under
the lock. A build that fails ends the run before it takes the card. The
builds run beside whatever holds the card, as any cargo build does: a timed run
of someone else's sees their CPU load.

**The stale copies go after the builds** (#906, from 0.12.0). Cargo never
deletes an old artifact: once the dependency graph under a warm worktree
changes (a `Cargo.lock` bump, a feature), every test executable relinks under
a new hash and its old `deps/<stem>-<hash>.exe` stays beside the new one with
its `.pdb`. On 2026-12-08 a profile after `main` moved grew a warm target from
about 150 to about 310 GB and filled the disk mid-build; deleting the 876
stale `.exe`/`.pdb` files freed 111 GB. So on Windows each build before the
lock reports what it built or found fresh (`--message-format=json-render-diagnostics`,
the build's messages on the console as before), and `gpu-plan --sweep` then
deletes, of each executable unit the builds reported, the copies they did not
report, and prints one line: the files removed and the GB freed. The report
spans two `deps/`: `.cargo/config.toml` pins the triple, so cargo builds the
host's units (build scripts, proc-macros and their libraries) under `debug/`
and the rest under `<triple>/debug/`, and each is swept on its own, with what
was reported in it. A unit is
what cargo's fingerprint says a copy was built as, its package, its target's
kind and name and its features: a bin and its own test harness share a stem,
two packages can each have a test file of one name, and a test built with
other features is a unit of its own, so none is taken for another's stale
copy. A copy goes with the files of its own `<stem>-<hash>`
(`.pdb`, `.d`, `.exp`, `.lib` on Windows, the binary and its `.d` on Linux),
never an rlib, an rmeta or another directory's file; a copy it cannot delete
(a running one) stays whole and is named, and a failed sweep ends nothing. A copy
of the same unit under another hash counts as stale whatever built it: should
two builds of one test resolve its dependencies apart (another package
selection, say), each run's sweep deletes the other's copy, which relinks at
its next run, before its lock. On Linux, whose script builds under the lock and keeps no report, the
sweep runs when the run ends, after the lock, and keeps the newest copy of each
unit.

The stale units' incremental directories go with them: cargo keeps one under
`incremental/` for every unit hash it ever compiled (on 2026-12-08 the warm
target's held 61.5 GB beside 6.5 GB of live `deps/`). Rustc names each
`<crate>-<id>`, the id its `StableCrateId` in base 36, a hash of the crate
name, cargo's `-C metadata` and the compiler's version that no file of
cargo's names, so the directory is tied to its unit by time: it keeps only
the session of its unit's last compile, whose name starts with the session's
start in base-36 microseconds, and cargo stamps the unit's
`.fingerprint/<package>-<hash>/invoked.timestamp` as it starts that compile
(0.05 to 0.4 s before, measured). A directory's candidates are the units of
its crate's name whose last compile started up to 30 s before its session; it
goes only when it has candidates and none is live, so a lib and its test
harness compiled together in an old build both go, and a directory no
compile's time names stays. Live: every unit a build reported (an executable,
an rlib or an rmeta naming its hash; the Windows profile reads them from its
builds), and in a key no build reported, the last compiled. A unit the build
just compiled is its own directory's candidate, so that directory stays. A
directory taken wrongly costs its crate one compile without the cache, never a
wrong build. `-KeepStale` / `--keep-stale` (`KEEP_STALE=1` through make) keeps
them all; `make target-sweep` does the same by hand (the make page).

**The profile's builds keep no incremental state** (#906, from 0.12.0): both
scripts run their cargo calls with `CARGO_INCREMENTAL=0` unless the caller set
its own, which wins. A profile's build is one-shot, so the state buys it
nothing, and on 2026-12-08 a GPU worktree's `target/.../debug/incremental`
reached about 180 GB and filled the disk. The setting enters a workspace
unit's hash (measured), so a warm worktree's first profile under it compiles
the workspace's crates again.

**The machine paths come before everything** (#894): each variable
`mk/gpu-profile-paths.txt` lists that the run's tests read (a `-Test` run's
targets, the other stage's tree when one is skipped, else the whole list) and
the environment lacks is named, and the run ends with nothing built and the
lock not taken: a test that finds no file at its path fails under the profile.
`make gpu-profile` exports the ones the clone's `local.mk` sets
(`MACHINE_PATHS`); the script run by hand needs them in its own environment.
The Linux script checks the same list before its lock.

**The machine comes last before the lock** (#904, from 0.12.0): a test the
machine cannot host fails under the profile, for the machine and not the
code, and never skips; a minimal tier of 2026-12-08 lost two Flash-Next
canaries to "not enough RAM" after the lock. So `gpu-plan --environment`
prints, for the run's test files (the tier's plan's, a `-Test` run's
targets, else every file of the manifest; none with `-SkipCargoTests`), what
each asks of the machine beside the card against what it has now, and a run
one file of which asks more ends there, each such file named with how much it
lacks, the lock not taken. What a file asks is its `needs` line in
`mk/gpu-tests.txt` and the need's `margin` line:

- `host-ram`: available physical memory, measured as the host plan reads it
  (`GlobalMemoryStatusEx`, `MemAvailable`). A file whose tests load Flash-Next
  through the server, whose host plan refuses a load that leaves less than
  its margin (`DEFAULT_HOST_MARGIN_BYTES`, 4 GiB), asks what its load holds at
  its peak: the `planned_bytes` of a plan its load logged, else the experts'
  line alone (33.2 GiB), the floor every load of the artifact holds. A test
  that opens the leaf itself plans nothing and has no line.
- `kv-disk`: free space on the KV-disk test volume, `IGNIS_KV_DISK_TEST_DIR`'s
  (the worktree's `.scratch/kv-disk-gpu` when unset), against the file's tier
  and the tier's margin on its volume (`VOLUME_MARGIN_BYTES`, 10 GiB, #897).
  `kv_disk_contention_gpu` and `live_move_contention_gpu`'s KV-disk leg also
  check it themselves before they load, through `skip_or_fail`, naming the
  directory, the free space and the need
  (`crates/server/tests/support/kv_disk_volume.rs`, whose tier both open). A
  short volume, run by hand or with `RUN_SHORT=1`, then ends the test there (a
  skip off the profile, a failure under it). Before this check the tests ran
  on, and reported the spill the volume turned away as "a spill lost work" or
  "the run went idle first". `server_cpu`'s `kv_disk_volume` holds those files'
  `needs kv-disk` line to that tier.

`RUN_SHORT=1` (`-RunShort`, `--run-short`) prints the same and runs anyway:
the files it named then fail. `DRY_RUN=1` prints the verdict at its end. A
machine that cannot be measured is not checked, as the load is not planned
there. `crates/runtime/tests/runtime_cpu/gpu_profile_margins.rs` holds each `margin` line
to the library's constant.

It runs three stages and reports each one's wall time at the end, so a slow
run says where the time went without anyone adding up per-test output
(GitHub #135):

| Stage | What it runs | Parallelism |
|-------|--------------|-------------|
| `kernel/build.ps1 -Test` | the leaf's own op tests (CTest) | CTest's own |
| `cpu f64 layer oracle` | `layer_reference_real`, `--ignored` | libtest default |
| `gpu tests (serialized)` | everything else `--ignored`, but `ignis-speech` and the legs that touch no GPU (`$NotGpuLegs`) | `--test-threads=1` |

The first stage's time is CTest's run, not the leaf's build: on #767's run of
2026-12-03, 753 of its 859 s were the op tests, one at a time
(`ignis_kernel_image_gemm_test` 111 s, `ignis_kernel_hq_verify_chunked_exact_test`
107 s and `ignis_kernel_image_attn_test` 84 s the longest).

An `ignis_kernel_moe_slot_trap_*` or `ignis_kernel_moe_nvfp4_decode_trap-*` test
that fails under Windows with "the display watchdog reset the card" twice does
not show a missing trap: most likely the driver did not report the trap in
either run, which can go on for some minutes
([#1015's finding](../findings/2026-12-24-a-launch-meant-to-trap-ends-at-times-at-the-windows-display-watchdog.md)).
Run that test again later. One that keeps ending so may hide another fault, such
as an out-of-bounds access. The rule the tests read a launch's end by has its own
test, `ignis_kernel_moe_trap_verdict_test`, which needs no card. Like
`ignis_kernel_launch_plan_test` it is a CTest executable, so CI does not run it:
`ctest --test-dir kernel/build -R ignis_kernel_moe_trap_verdict_test` runs it
alone.

The middle stage exists because the f64 layer oracle touches no GPU: it
reads the stored weights through a memory map and evaluates them on the CPU.
It was paying for ADR 0006's exclusivity that it never needed, so it now
runs at full parallelism and the serialized stage skips it by name. It still
runs under `IGNIS_GPU_PROFILE=1`, so a missing artifact is a hard failure
there too. The `--ignored` legs that touch no GPU are skipped by name as
well (`$NotGpuLegs`): the server's speech legs (the dictations through the
route on the CPU and the diarizer's legs, which need the study disk, and the
speech catalog's download), the Flash-Next artifact's expert hash
(`flash_next_artifact`'s `real_flash_next_expert_bytes_are_the_converters`,
about 160 s over the 71.8 GB container), which guards the artifact's bytes,
not the code: the conversion's chain runs it once the container is packed,
and a pack by hand is followed by it by hand
(`tools/flash-next-converter/README.md`, #901), and the DFlash2 drafter of
Qwen4-35B-A3B's NVFP4 file opened from that file (`qwen4_nvfp4_artifact`'s
`the_nvfp4_files_dflash2_drafter_opens_from_the_file`, seconds), which guards
the file and runs by hand after each `ignis-artifact-experts pack` of it
(#851). Each binary tests that its
legs are listed.

**Each test binary's time and loads** (Windows, #710). The script reads every
cargo run of tests line by line on its way out and ends with two tables beside
the stage wall time: each test binary that ran a test or loaded a model, slowest
first, with its seconds, its tests, its loads, its repeats, its `earlier`
configurations and its load seconds; then the 25 slowest tests with their
loads. Under `IGNIS_GPU_PROFILE=1` each step of a model load prints one
`ignis.gpu_profile.load:` line with the seconds no other line gave, greppable
in any GPU test's output, the profile's or a single binary's run by hand:
`ignis_artifact::materialize` one for each artifact file it places (a drafter
or a companion in a file of its own is a line of its own), and a model's
construction (`ignis_artifact::load_span`) the rest. So a binary's load
seconds, the lines' sum, are its loads' whole price.

```text
ignis.gpu_profile.load: artifact=<file> device_bytes=<bytes> host_mapped_bytes=<bytes> fp8_bytes=<bytes> tensors=<count> seconds=<s>
ignis.gpu_profile.load: model=<id> ... lanes=<n> ... spec=<backend> draft_tokens=<n> ... seconds=<s>
ignis.gpu_profile.load: step=<open|pool_graphs> artifact=<file> seconds=<s>
```

A load is the line that names `model=`: the 27B's leaf
(`model_load::load_qwen38_27b_with_pool_slots`), a Flash-Next or Qwen4
program's construction (`FlashNextEngine::load_artifact`, the runtime's
`FlashNextLeaf::load_model`: the leaf, the pool, the graphs) and the image
model's (`ImageLeaf::load`). Its fields are the load's configuration: the
artifact, the KV format, the chunk, the context, the lanes, the vision
reservation, the rope factor, the placed and the FP8 bytes (the exceptions'
mark), the speculation and its window, the prefill routes, and a Flash-Next
load's expert cache, pins, rebalancing, lending and pool. A load whose line
an earlier load of the binary printed, its seconds aside, is a `repeat`; a
configuration an earlier binary loaded counts once in the binary's `earlier`.
The `step=` lines are the runtime's other steps: a Flash-Next leaf's opening
(the expert residency, the n-gram table) and a 27B leaf's pool and graphs
(with its pool's bytes, which the repeat count does not read). A
test that places an artifact with no model prints the `artifact=` line alone,
which counts in its load seconds and not in its loads. A 27B load is about
10 s (#767's run: 7.7 s to place the weights, 9.6 to 9.8 s for a server's
whole load). The round identity test also prints each of its
loads' seconds and its checks' under the load's name
(`round_identity_gpu <load> <weights>: load ... s, checks and release ... s`).

**The test profile is optimized** (`[profile.dev]` and `[profile.test]`,
`opt-level = 2`). The f64 oracles are CPU-bound on scalar `f64` with
per-element NVFP4/W8 dequantization, and at the default `opt-level = 0` they
dominated the serialized stage. Rust applies no fast-math, so every `f64`
result and every measured tolerance is bit-identical to an unoptimized
build; `debug-assertions` and the overflow checks that follow them stay on.
The oracle also spreads its output rows over threads, which for the same
reason cannot move a bit: a row's sum is computed by the same code in the
same order whatever the split, pinned by a unit test that compares schedules
bit-for-bit and by `layer_reference_real` still matching the committed
fixtures, which were recorded by the scalar path.

**"Free" means one process on the card for the whole run, not just a free
card at its start.** The
preflight inspects the GPU once, before the run starts; nothing stops a
second GPU-touching process from entering while the sweep is under way. One
clean profile run peaks at **26.1 GiB of the 5090's 32.6 GiB** (measured
2026-09-13, sampled every 15s across two consecutive runs), so the headroom
left for anything else is about 6 GiB — less than one more artifact load. A
test binary that loses that race dies the way GitHub #145 recorded it: an
abrupt process exit, `exit code: 1`, no panic text and nothing printed
despite `--nocapture`, and the same test passing immediately when re-run
alone. Two unrelated tests died that way in one session, which is what a
contended card looks like from inside a test log — there is no diagnostic
that says so.

So before launching **any** GPU work — the profile, a bench run, a gate
leg, a single `--ignored` test — check that nobody has already launched
some. That includes another agent session in another worktree: the
worktrees are separate, the card is not. `nvidia-smi` (or
`scripts/gpu-preflight.ps1`) plus `tasklist` for stray `*_gpu-*.exe`,
`ignis-server`, `ignis-bench` and `ninfer*` processes answers it in one
step; `make gpu-status` prints both and the GPU lock's holder, and
`make gpu-guard` turns them into a pass/fail.

### Who holds the card

One run fits the card at a time, and the one that loses dies with no
diagnostic, so `make gpu-status` and the preflight come before anything on
the GPU. What holding the card means depends on where the agent's own model
runs:

- **A local agent.** Its model is served from this card, by ignis or another
  engine, so the process holding the card is the agent itself. The agent
  never launches GPU work and never stops that server: it hands the GPU step
  to the user, who stops the engine that serves the agent, runs the step and
  restarts the engine.
- **A hosted agent** (its model runs elsewhere). Whatever holds the card
  belongs to someone else: another session or worktree, a running ignis, the
  user's own work. Wait or ask; never stop a process you did not start.
  The GPU lock names that holder (`make gpu-status`: its pid, worktree and
  command), and the profile, `make kernel-test` and `make gpu-run` do the
  waiting themselves, up to `GPU_LOCK_WAIT`.

An agent that does not know which case it is in asks the user.

Runbook:

```powershell
# 0. Check nobody else is already running GPU work -- another agent session
#    in another worktree counts. make gpu-status: nvidia-smi for held memory,
#    tasklist for stray *_gpu-*.exe / ignis-server / ignis-bench / ninfer
#    processes, and the GPU lock's holder.
# 1. A local agent: the user stops the engine that serves the agent and runs
#    steps 2-3. A hosted agent: nothing is stopped; the card is free, or you
#    wait or ask.
# 2. Builds + lock + preflight + profile in one step: builds what it will run
#    (no card needed), waits for the GPU lock (up to -WaitSeconds, naming its
#    holder), refuses to proceed while the GPU is held (and names the
#    offending process); on a free GPU, runs the leaf's op tests and the
#    #[ignore]d Rust GPU tests under IGNIS_GPU_PROFILE=1, then clears it and
#    frees the lock. First of all it names any machine path its tests read
#    that is unset (local.mk's, which make gpu-profile exports) and ends.
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/gpu-profile.ps1
# -ThresholdMiB <n>    forwarded to gpu-preflight.ps1
# -SkipKernelBuild     Rust tests only, skip the kernel leaf's build and op tests
# -SkipCargoTests      kernel leaf only, skip the cargo builds and stages
# -Test a,b            only these #[ignore]d tests, each alone (a ticket's own)
# -WaitSeconds <n>     how long to wait for the GPU lock (900)
#    Any other GPU command (an example run in process, a server started by
#    hand for a bench) runs under the same lock and guard:
#    make gpu-run CMD='cargo run --release -p ignis-core --features cuda --example span_logits -- ...'
# 3. A local agent: the user restarts the engine that serves the agent.
```

`make gpu-profile` runs the same script; `GPU_PROFILE_ARGS` forwards its
switches (`make gpu-profile GPU_PROFILE_ARGS=-SkipKernelBuild`). On Linux it
runs `scripts/gpu-profile.sh` (#226): the same three stages and exit codes,
`--skip-kernel-build`, `--skip-cargo-tests`, `--threshold-mib <n>`,
`--test <name>` (once per test) and `--wait-seconds <n>`, the
guard being `mk/linux/gpu.sh`, the lock `mk/linux/gpulock.py` and the marker
`${TMPDIR:-/tmp}/ignis-gpu-preflight.ok`. It does not yet do what #710 gave
the Windows script: it builds under the lock, its `--test` builds the whole
workspace, and it prints no per-binary table (the load lines are there).
Its selftest is `mk/linux/gpu-profile-selftest.sh`, the lock's
`mk/linux/gpu-lock-selftest.sh` (`mk/windows/gpu-lock-selftest.ps1` on
Windows); no run on a real Linux card has happened yet.

`scripts/gpu-preflight.ps1` still exists as the standalone check
(`scripts/gpu-profile.ps1` calls it) for a quick "is the GPU free" query
that doesn't run anything.

### The quick tier: `make gpu-profile-quick` (#892)

The whole profile is hours long; most of it covers areas a change does not
touch. The quick tier runs what the diff's areas need:

- **The manifest**, `mk/gpu-tests.txt`, lists every GPU test file once, with
  its tier and the areas it covers: `quick`, run when the diff touches one of
  its areas, the file itself or a support file it includes (`#[path]`, `mod`);
  `full`, run only by `make gpu-profile`, for a file that is exhaustive (every
  load, width or arm), runs more than about four minutes, or measures rather
  than checks; `canary`, run whatever the diff, one served test per model
  family (the 27B, Flash-Next, Qwen4-35B-A3B); `narrow`, an exhaustive file
  the quick tier runs as a quick one under env knobs its own source reads
  (`env K=V...`), picked so that each code path (each drafter, round shape,
  load family) runs once, with what that leaves out after a colon, which the
  plan prints; the full profile runs it whole. Today `round_identity_gpu`
  alone, an estimated 6 of its 43 minutes (#901: an arm's sessions only where
  its switch reaches the load, and the NVFP4 body under `fp8` alone). The other exhaustive files stay `full`,
  the manifest's header says why. An `area` line names the paths
  an area claims; a `ctest` line, the op tests (a CTest name prefix) a kernel
  change in its areas runs. The file's header gives the format.
- **What is claimed by no area runs everything.** A changed path under
  `watch` (the kernel, every crate's `src/`, the build files) that no area
  claims and no `cpu` glob exempts runs every quick file, and one under
  `kernel/` every op test: the engine's shared core (the step, the scheduler,
  the model and sequence ABI) is left unclaimed on purpose. A change outside
  `watch`, or only under `cpu` (docs, the Playground, speech, this tool),
  runs the canaries alone.
- **The plan** is `crates/gpu-plan` (no dependencies, no GPU), which both
  profile scripts call: `cargo run -q -p ignis-gpu-plan --bin gpu-plan --
  --base <ref>` prints each file with why it runs, the full files the diff
  touches that it leaves out, `ctest none|all|<regex>`, one
  `run <package> <binary>...` per package and one
  `narrow <package> <binary> K=V...` per narrowed file. `--head <ref>` plans
  a commit range without checking it out.
- **The minimal tier** (from 0.12.0), `make gpu-profile-minimal`
  (`--minimal` to `gpu-plan`, `-Minimal`/`--minimal` to the scripts), takes
  about 30 minutes at most, measured (about 40 for a diff to every area's
  kernel files, whose op tests have no budget; unmeasured files and start-up
  on top): the canaries; for each area the diff touches (or
  whose file's support file it changes) the area's one `minimal`
  representative, a quick or canary file that runs its main path in about two
  minutes; the quick files the diff changes, taken shortest first by their
  `measured` line while the sum stays within `minimal-budget` (15 minutes; a
  file with no `measured` line counts 2), the rest named in the plan as "left
  to quick (over minimal's budget)"; CTest's prefixes of the touched
  kernel areas, and for a kernel path no `ctest` line claims the manifest's
  `smoke` set (about 80 s) in place of every op test. A path no area claims
  runs every area's representative, not every quick file; narrowed and full
  files do not run.
- **The run** is the profile's, from the same script (`-Quick`, `-Base`,
  `-Skip`, `-DryRun` on Windows; `--quick`, `--base`, `--skip`, `--dry-run` on
  Linux): the builds before the lock (Windows), then the lock, the preflight,
  CTest with the plan's filter, the CPU oracle when the plan names
  `layer_reference_real`, and each package's binaries serialized as stage 3,
  every one run however an earlier one ended, then each narrowed file on its
  own with its env set for that run alone. `GPU_QUICK_SKIP` names files a
  gate already ran green on the same tree.
- **The guard**: `cargo test -p ignis-gpu-plan` fails when a file holding an
  `#[ignore]`d test (under a crate's `tests/` or `src/`, speech aside) is not
  in the manifest, when the manifest names a file, an area or a CTest prefix
  that does not exist, a glob that matches nothing, or a `narrow` key its
  file's source holds no `"K"` literal of (a typo guard: it does not prove
  the test reads the key, only names it), an area with no `minimal`
  representative or more than one, a representative outside its area or not
  a quick or canary file, no `smoke` line, a `measured` line that names
  no file of the manifest or a file twice, or a test file whose `#![cfg]`
  asks for a feature other than `cuda`, which the profile compiles out
  (#901: three attn-tap files sat in `full`, run by no tier); from 0.12.0
  (#904) also a `needs` line that names no test file of the manifest, a file
  twice for one need or a need with no `margin` line, and a file whose source
  holds the `"IGNIS_KV_DISK_TEST_DIR"` literal with no `needs kv-disk` line,
  or the reverse. A new GPU test file takes its line in the same commit, and
  its `needs` line when it loads Flash-Next through the server or writes on the
  KV-disk volume; a file whose tests the profile never
  runs (a feature it does not turn on, a not-GPU leg) is `exempt` with its
  reason.

**When each tier runs** (from 0.12.0):

- **minimal**: a small GPU change landing on `main` outside a spec, or a check
  the coordinator chooses during a spec when a merge is risky (`GPU_QUICK_BASE`
  set to the integration branch). Never by default for each ticket: a ticket
  runs only its own GPU tests, and only when it needs the card;
- **quick**: a spec's end gate;
- **full** (`make gpu-profile`): a minor release (x.y.0), or when the owner
  asks; the full files and what a manifest line may have missed run there.

A gate run again on a tree that has not changed since (one stopped half way)
skips the files it already ran green (`GPU_QUICK_SKIP`); a dry run first
(`DRY_RUN=1`) says what it will run.

## Testing one area

- Recording the canary oracle fixture or comparing an engine against it (G1),
  or reading the canary suite's thinking-only verdicts:
  [testing/canary-oracle.md](testing/canary-oracle.md).
- Recording or scoring the vision canary fixture (multimodal prompts against
  the reference's answers): [testing/vision-canary.md](testing/vision-canary.md).
- Testing `/v1/decide` (`locate` over a text state, the shortlist, the
  entailment fixture, the twin set): [testing/decide.md](testing/decide.md).
- Testing the image model's media against Pillow (the resize fixtures, the
  WebP condition image): [testing/image-model.md](testing/image-model.md).
- Testing the speech model (the speech oracle, `server_vad`'s VAD oracle, their
  legs on the study disk): [testing/speech.md](testing/speech.md).
- Testing structured output's grammar (the per-token reference on the real
  tokenizer, the independent validator, the bench's bounds):
  [testing/structured-output.md](testing/structured-output.md).
- Running a bench (the measuring rule, TTFT, the multimodal TTFT cell, the
  KV-format A/B, the 27B's rounds served executable against executable,
  structured output free and held with each drafter,
  Flash-Next's expert cache levers off and on, Qwen4-35B-A3B's defaults, the
  expert residency's step in its parts, the harness's request deadline, the
  decisions' table under each value of `undetermined`):
  [testing/bench.md](testing/bench.md).
- Running the gate that admits an artifact or a route's numerics (ADR 0082's
  three legs): [testing/gate.md](testing/gate.md).

## Where tests live

- Unit tests: `#[cfg(test)]` modules, in the file they test.
- Integration tests: one file per behavior, named for what it verifies
  (cf. `real_artifact.rs`), under `crates/<crate>/tests/`:
  - **CPU-only, the default:** a module of the crate's CPU suite,
    `crates/<crate>/tests/<crate>_cpu/<file>.rs`, with its `mod <file>;` line
    in the suite's `main.rs` (GitHub #895). The suite is one test executable,
    so the crate and its dependencies link once, not once a file; run one
    file with `cargo test -p <package> --test <crate>_cpu <file>::`. The
    shared support (`tests/support/`, `tests/common/`) is declared once in
    `main.rs`, and a module reads it as `crate::<name>`
    (`use crate::switch_support;`). A suite one model's tests share with
    another's is the same file mounted twice: once at the root, and again in
    a module file of its own beside it that `#[path]`s it
    (`qwen4_held_tools_http.rs`), each beside a free function the
    file reads through `super::` (`structured_output_http.rs` reads
    `super::structured_family()`, `held_tools_http.rs`
    `super::held_family()`): the file's opening comment names that function,
    and each mount defines it. The second mount is never a `mod name { ... }`
    block in `main.rs`: a `#[path]` inside one is read from a directory named
    after the module, and Linux and macOS do not resolve `..` through a
    directory that does not exist, so the suite compiles on Windows alone.
  - **A file of its own** in `crates/<crate>/tests/`: a GPU test
    (`#[ignore]`d, listed in `mk/gpu-tests.txt`; `cargo test -p
    ignis-gpu-plan` fails on one inside a suite), and a CPU test that cannot
    share a process with the suite's other tests, which run on parallel
    threads beside it:
    - it installs the process's `tracing` subscriber, or captures through a
      scoped one (`set_default`, `with_default`): tracing caches a callsite's
      interest process-wide, and a test of another file reaching the same
      callsite with no subscriber can leave the capture empty;
    - it acts on the process: a signal it raises (`stop_signal_unix.rs`), a
      child that holds every descriptor the process has open
      (`entry_lock_spawn.rs`), a kernel no other test may run beside
      (`crates/speech/tests/avx2_gate.rs`);
    - its file holds code gated on the `cuda` feature (`real_artifact.rs`,
      `model_kind.rs`, `logging_startup_events.rs`, `image_weights_cpu.rs`):
      moved into a suite, it would make the move a change that touches the
      GPU ("Done means"), so it moves with the GPU tests' own grouping.

## Writing the tests

- The standard loop is red-green, driven by the `/tdd` skill.
- A model, artifact or fixture path comes only from its environment
  variable, listed in `local.mk.example`, never as a default in the source:
  `ignis_artifact::machine_path("IGNIS_...")` in Rust (unset, it names no
  file, so the test's own `skip_or_fail` branch decides). A new variable goes
  in `local.mk.example` and in `MACHINE_PATHS` (`mk/config.mk`), and in
  `mk/gpu-profile-paths.txt` when a GPU test reads it;
  `crates/server/tests/server_cpu/machine_paths.rs` fails otherwise (GitHub #894).
- Logging on the prefill/decode path: the hotpath lint
  (`crates/logging/src/hotpath_lint.rs`) fails `cargo test` on an
  INFO-or-above `tracing` call or a raw `println!`/`eprintln!`/`print!` in
  its hand-maintained list of hot-path files. It makes the hot-path logging
  constraint checkable in review, not only provable later at the G4 gate; a
  `hotpath-lint-allow:` comment marks a reviewed, intentional exception, never
  a silent one.

### A launch plan and its CPU test

A kernel's launch geometry (its grid, tile, wave, group size or CTA shape)
follows the card it runs on, never a constant tuned on one card (spec #954,
#955). The card's SM count, L2 size, shared memory per SM and compute
capability are read once per device into one record (`DeviceRecord` in
`kernel/src/launch_plan.h`, read by `kernel/src/device_record.cu`): a kernel
takes them from it and asks the device for none of them itself. Its plan is a
pure function of the record and the call's shape, written in that header,
which includes no CUDA header; the kernel's source asserts the constants the
plan reads (a tile's tokens and outputs) against its own, and launches what
the plan returns. What the runtime reports of a kernel rather than of the card,
its CTAs an SM (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`), is the plan's
input, read beside the record.

The plans' test is `kernel/tests/test_launch_plan.cpp`
(`ignis_kernel_launch_plan_test`), a CTest executable linked against nothing:
it creates no CUDA context, so it runs on a card another process holds and on
a host with none. A plan added or changed takes its case there, held on the
RTX 5090 (170 SMs, 96 MiB of L2) and on a 36-SM card with 32 MiB of L2 (the
card spec #954 projects onto), at the shapes the stage runs, and the input
read from the runtime named in the case. Each expected value is worked out by
hand from the rule the plan states, never by the plan's own expression, and a
plan that keeps a launch as it was holds, on the RTX 5090, the grid the kernel
launched before. Once the leaf is built, `ctest --test-dir kernel/build -R
ignis_kernel_launch_plan_test` runs it alone; the op tests of the GPU profile
run it with the rest. CI does not: `ci/<n>` runs `cargo test`, which builds no
CTest executable. No area of `mk/gpu-tests.txt` claims the header or the test,
so a change to either runs every op test in the quick tier.

## GPU tests that compare output or load an option

Every ignis leg of a bench or a gate runs with the loop guard off:
`--model-loop-guard off`, or `LOOP_GUARD=off` on `make start` (`make config`
prints the flag). The server's default, `rewind`, takes a looping reasoning
back and nudges the model, so wherever it acts the output, the token counts
and the timing differ from a reference that has no guard (ADR 0052). The
in-process GPU tests that compare output (`openai_http_gpu.rs`,
`hq_canary_gpu.rs`, the `LiveServer` ones) build their server without a config
and run with it off; one built from flags or a config gets `rewind`, and a new
one that compares output passes `--model-loop-guard off`.

`ignis-server` takes the engine shape the run needs as flags (each over its
own env var, each validated before any loader work starts): `--model-prefill-chunk`
(default 1024, a nonzero multiple of 128), `--model-max-context` (default
40960 — a 32K prompt plus an 8K generation budget), `--model-kv-format` (`bf16`
or `hq-e8-2b`, default `hq-e8-2b` since GitHub #123 wired its attention
routes — ADR 0022's serving default) and
`--vram-kv-pool-bytes` (default: the KV pool policy's, ADR 0045 -- the rest of the
VRAM budget on the 27B, GitHub #210; 524,288 tokens shared by the lanes on
Flash-Next with its experts streaming; the plan, logged as
`ignis.runtime.vram_plan` or `ignis.runtime.flash_next_plan` with its
`kv_pool_policy`, `kv_pool_pages` and `kv_pool_tokens`, refuses a start that
cannot hold one `--model-max-context` sequence and a page per retained slot). The
pool is named in bytes or in tokens (`512Ktok`); the plan turns either into
pages at the model's own bytes per token (9,216 on the 27B under hq-e8-2b,
65,536 under BF16; 4,224 on Flash-Next under hq-e8-2b, KV and indexer keys).
On the 27B the resident-token capacity is logged at load as
`ignis.runtime.kv_pool`, so a run's KV profile is read off the events rather
than computed from a flag. A request that names no cap generates at most
`--model-default-max-tokens` (38,912; `0` = up to the context), and a test that
needs a request to run to the context sends `max_tokens` or that `0`.

Speculation is a load option too (GitHub #150): `--spec-backend dflash2
--spec-draft-tokens N` (both flags or neither; N in 1..15 for `dflash2`, past 7
two round shapes, in 0..7 for `mtp` on the 27B and 1..7 on Flash-Next, in 1..7
for the test-only `verify-only`) binds the drafter's 66
`dflash2/*` objects and grows the prefill scratch by the drafter's context
append; its sequence pool carries the drafter window per slot (40 MiB each
slot, GitHub #152); `ignis.model.loaded` records it as
`speculation`. Absent, the load, its plan and its VRAM report are exactly what
they were before the option existed. `crates/core/tests/speculative_load_gpu.rs`
pins the VRAM delta; `crates/core/tests/dflash2_window_gpu.rs` checks a
prefill's window against a host f64 recomputation from the target's taps.
`crates/core/tests/speculative_round_gpu.rs` proves the verify round (GitHub
#153) with a fake drafter under the test-only `verify-only` backend, whose
sequence pool must be built for that backend too.
`crates/core/tests/dflash2_round_gpu.rs` proves the real drafter in the round
(GitHub #155): greedy spec-on against spec-off on the canary prompts at widths
1, 4 and 8, its graph replay against eager, a lane at extent 0 leaving its
window untouched -- and, continued by a round or by a prefill, writing that
round's anchor into its window before anything else (GitHub #157, checked
against a lane that never ran at extent 0) -- and a mid-generation
snapshot/restore. Every stream is cut
at the turn's first `<|im_end|>`/`<|endoftext|>`, where the server stops: past
it the model loops on chat markers and the verify and decode tilings part by
several logits on text no request emits. It prints acceptance
per round and the mean committed tokens per full-window round against the
reference's 3.4–5.75 band — read that line from the profile's output; a mean
below the band is a finding to file, not a test failure. The drafter's rewrite
checkpoint is retired (blob format 5): `dflash2_window_gpu.rs` asserts a
snapshot no longer lists it. `crates/runtime/tests/cuda_leaf_dflash2_gpu.rs` drives the same
drafter end to end through `RuntimeCompute`: the leaf passes no drafts, and
every round's speculative counters match the lane's extent and committed run.
The acceptance replay of recorded agent turns (GitHub #267,
`crates/core/tests/dflash2_replay_seams_gpu.rs`) walks a turn in
teacher-forced rounds. The recorded token after a lane's run is its pending
token, so it must be a vocabulary id; the pad past a recording's end is taken
only after a stop id, and leaves no pending token until a prefill gives one.
Only greedy lanes may be forced, and only on 27B loads.
On a DFlash2 load of two round shapes (GitHub #692) the seams read the shape
their window names: the proposal readout runs that shape's forward, the verify
logits readout reads that shape's rows and refuses after a round of the other
shape, and a forced round may name its shape and its drafts
(`step::decode_program_verify_forced_with`, `TeacherForcing`), running at that
shape whatever `IGNIS_ROUND_SHAPE` says and, offered drafts, eagerly. The plain
round's rows come from `dflash2_readout::plain_round_logits`. The numerical
class of the extended round (`crates/core/tests/extended_round_class_gpu.rs`,
ADR 0104) stands on all of them. A forced round may instead name each lane's
shape (GitHub #713, `TeacherForcing::lane_shapes`): lanes of both shapes run
one mixed round, its drafts placed by group, and its rows are read by group
(GitHub #717, `dflash2_readout::mixed_verify_logits`, each lane's rows in the
caller's order at its own shape's stride), a read refused after any other
round, as the one-shape read is after a mixed round. The mixed round's
numerical class (the same test, ADR 0106) stands on them.
The same instruments under the 27B's MTP head (GitHub #626,
`crates/core/tests/mtp_replay_seams_gpu.rs`, both bodies): the chain readout
(`mtp_readout::chain`) runs the round's own chain once, eagerly at width 1,
and its drafts are the next round's (a forced round whose recording is the
read drafts takes them all); a sequence read before every round generates
what one never read generates, under BF16 and, past the hq ring's first lap,
under hq-e8-2b, where the readout gives the head's residual window and ring
words back. The head drafts under the fixed draft only, so a sampling lane is
never forced on an MTP load. Its replay (`crates/runtime/examples/mtp_replay.rs`,
records read by `tools/mtp-replay/records.py`) is its own check on one
recorded turn: it exits 1 if any round's read drafts were not the round's.
What a round costs under the head (GitHub #628,
`crates/runtime/examples/mtp_round_cost.rs`) is `verify_width_cost`'s
method on the head's loads at each window, beside the verify substrate alone
at the same window, lanes and context: the difference is the head's chain and
commit, and the substrate's slope is a verify column's. Its table and the
replay's records are what the comparison of adaptive extents reads
([finding](../findings/2026-11-15-the-27bs-mtp-head-measured-on-the-rtx-5090.md)):
`tools/mtp-replay/extent.py` (GitHub #629, its CPU check `test_extent.py`)
rates the fixed windows, the head's confidence stop and the lane's acceptance
history over the records at the table's costs, under three ways a round could
pay, and reads no clock: two runs give the same bytes
([finding](../findings/2026-11-16-an-adaptive-extent-for-the-27bs-mtp-head-replayed-offline.md)).

Vision is a load option too (GitHub #177): `--vision-enabled` (with
`--vision-max-tokens N`, default 32,768 merged tokens) binds the 333 `vision/*`
objects in their stored Q4/Q5/Q6/W8/BF16 formats and reserves, inside
`ignis_model_load` and so before the sequence pool is built, the encoder
workspace for one item of `min(item bound, V)` and the embedding pool floored
at one `[5120, V]` item for `V = min(max_context, N)`. The item bound is the
processor's (`ProcessorOptions::max_item_tokens`, 16,384 for this artifact),
which the server hands to the load as `vision_item_max_tokens`;
`kernel/tests/test_vision_workspace.cpp` pins the encoder's workspace for a
32,768-token item. The encoder workspace is not an arena of its own
(GitHub #212): the prefill scratch is sized for the larger of the two, and
the VRAM plan shows it as one `workspace` line. `ignis.runtime.kv_pool`
reports what vision adds — the output transient plus the scratch's growth —
as `vision_reserved_bytes` beside the pool's `token_capacity`.
`crates/runtime/tests/vision_shared_workspace_gpu.rs` checks, on a DFlash2
load, that an image request, an image prefill interleaved with decoding text
lanes and a three-image prompt whose encodes land between prefill chunks
generate the tokens recorded before the arena was shared
(`IGNIS_RECORD_VISION_WORKSPACE_TOKENS=1` re-records them).
Absent, nothing vision-related is
bound or allocated. `crates/core/tests/vision_load_gpu.rs` pins the VRAM delta
(weights plus the reported reservation) and prints the reservation at the
default envelope; `kernel/tests/test_model_load_vision_options.cpp` pins the
envelope check and the leaf's vision schema host-side.

Since GitHub #195 `--vision-enabled` combines with `--spec-backend dflash2`: both scopes bind
in one load, the drafter's context append takes the span's KV positions (what
the reference's own prefill sink captures on a multimodal span), and the verify
round rotates its columns at `position + rope_delta` from its own staging, the
way a decode round already did. `crates/server/tests/vision_dflash2_gpu.rs` is
that load's check — the canary floor on it, greedy verify rounds against the
same load's own plain decode rounds, and the acceptance on the text after an
image against the 3.4–5.75 band. The verify round's rope staging exists only
when vision is loaded, so a text-only speculative load allocates nothing new.

Since GitHub #193 multimodal requests share prefixes under a media-aware
identity (the match key, ADR 0029). `crates/server/tests/vision_prefix_reuse_gpu.rs`
is its check on the real model: siblings over one system prompt sending
same-size flat swatches — identical token ids — where the other colour shares
only the system block and still names its own colour, and the same colour
reuses past the image, through a retained checkpoint with prompt reuse on and
through the sibling prefix cache alone with it off.

Since GitHub #249 a request whose image spans the opener's page floor lends the
pages below the opener to a pages-only link at its capture on the 27B too
(ADR 0029). `crates/server/tests/vision_checkpoint_link_gpu.rs`
holds the claimants standing on that link, which ends inside the picture, to a
cold prefill split at the same boundaries (the serving chunk set to the first
turn's opener, the next turn ending at its own): the identical repeat against
the first turn, and the next turn from the device and back from KV-RAM, token
for token. An unsplit cold prefill is printed beside them, not asserted. Its
second test is the common next turn, whose floor lies past the picture: it
publishes a prefix chained over the link and captures over that, and both it
and the turn after it, which stands on the chain, are held to a cold prefill.
There the serving chunk is half a page and every opener the conversation is
cut at is a multiple of it, so the cold prefill cut every chunk is cut where
each claimant's whole history was; the test compares the chunks' ends too.

`crates/server/tests/vision_mixed_load_gpu.rs` (GitHub #181) is all of the
above at once, in the serving shape: one load behind the HTTP router with
`--vision-enabled`, `--spec-backend dflash2`, prompt reuse on, a 128-token prefill chunk, and
every image fetched by URL from a loopback server. Three text lanes decode
while an image request prefills between their rounds; same-size swatch
siblings each name their own colour; and with the KV pool sized to exactly one
4,096-token context, an Interactive request reserving all of it evicts the one
Agent image request to KV-RAM, which is restored and still describes its image.
The request log it prints names the evicted and restored request id and each
request's `spec.*` counters.

Since GitHub #624 `--vision-enabled` combines with `--spec-backend mtp` on the
27B too. `crates/core/tests/mtp_vision_gpu.rs` holds the head's rows after an
image prompt to its weights in double precision (`evaluate_mtp_head_at_axes`):
the rows at and around the image (its columns embedded where the next token is
a placeholder, three MRoPE axes a row), the frontier's first draft and the
round's chain, the first verify round's commit and a plain round's row (at
position + rope delta), each with a control that lands far outside the bound,
the prompt in one span a chunk against one span bit for bit (the
`mrope_previous` path), and the host residency's rows against the device's.
`vision_dflash2_gpu.rs`, `vision_mixed_load_gpu.rs`, `vision_prefix_reuse_gpu.rs`
(server) and `cuda_leaf_vision_gpu.rs` (runtime) each have an MTP test beside
their DFlash2 or drafter-less one, and `vram_plan_gpu.rs` holds the head's
vision load to its plan under both residencies; the interleaved test there
holds the text lanes to their tokens alone, the image request joining no round.

`crates/server/tests/mtp_serving_gpu.rs` (GitHub #623) is the 27B's MTP head
served the same way, through `load::prepare_model`/`load_model` from the flags
an operator passes: greedy text against the same flags at a window of 0 (no
speculation) up to ADR 0056's near tie, judged on that load's prefill route;
each route request's `spec.*` against the engine's run of the same prompt and
`/metrics`; a `json_schema` answer that drafts and a request at the API's
defaults; the thinking budget's forced close and the loop guard (tuned to act
on any reasoning) on the MTP load and on the window-0 load alike (spec #618,
story 14); then a pool at its floor (one context, a page per retained slot, a
page a lane and a retained slot for the head's holders), where an Agent request
goes through KV-RAM for an Interactive request reserving the whole context,
first on the load because retained state would stand in the room, and eight
siblings share a system prompt, one a lane. Its own binary: the request log is
the process's global subscriber.

**The verify round's rope delta is a deliberate departure from the reference.**
The reference's DFlash2 round passes its proposal positions for both the cache
and the rotation and carries no rope delta in its decode ingress at all, while
its ordinary decode batch and its MTP round both add the sequence's — so on the
reference a multimodal sequence's verify columns and its decode rounds
disagree. The spec (GitHub #174, §Compute seam)
asks for `rope_position = position + rope_delta` on *every* decode and verify
round, and ignis follows the spec. Expect a live/live comparison against the
reference with `--vision --spec dflash2` to show the reference's own
divergence, not ours; the vision canary fixture was recorded without
speculation, so it stays the right oracle either way.

**BF16 is the oracle format (ADR 0022).** Every correctness check in the GPU
profile asks for it by name — `--model-kv-format bf16` at the server, and
`ignis_core::KvFormat::Bf16` on both `load_qwen38_27b` and `SeqPoolBudget`
in a test that drives the leaf directly. A test that inherits the default
runs hq, which is right for the serving-shape checks (the HTTP surface, the
TTFT instrument, the `CudaLeaf` smoke test) and wrong for anything carrying
a derived tolerance.

## The sm_86 gate

A release built for `86;120a` runs on RTX 30 cards that no CI runner and no
default suite covers. Before a release whose range touched the kernel leaf or
the server's architecture module, the release's coordinator runs this gate on
an sm_86 card (spec #474, #484). The range's check:

```
git diff --stat "$(git describe --tags --abbrev=0 --match 'v*')".. -- kernel/ crates/server/src/config/arch.rs
```

Output means the gate runs; none means it does not. A failure of any part
stops the release. Check `make gpu-status` first, as for any GPU run.

1. **Quality**, by the method of
   `docs/findings/2026-11-03-first-light-on-sm86.md`: #340's gate 1 windows,
   16 of 4,096 tokens, dumped by the `span_logits` example at chunk 1024, KV
   `hq-e8-2b`, on the route an 8.x card runs unset (spec #503, #515): the dense
   prefill, the integer band and ignis's own gated delta net prefill, named by
   `IGNIS_MODEL_PREFILL_LINEAR=int8 IGNIS_MODEL_PREFILL_ATTENTION=int8
   IGNIS_GDN_PREFILL=ours` (the example reads the variables, not the card's
   default), scored top-64 against the BF16 checkpoint (`kl_top64` in
   `crates/bench/src/flash_next/kld.rs`). The reference is a set, about 90 MB,
   that holds the BF16 model's 64 most probable next tokens per position and
   the windows themselves. It stays out of the repo:
   `tools/kld-gate/ref_top64.py` builds it from the BF16 checkpoint on the
   RTX 5090 (`tools/kld-gate/README.md`), and the coordinator carries it to
   the card. The limits are derived from the RTX 5090 on the same route, the
   same windows, chunk and reference set: the same dump there under the same
   three variables, scored by the same command, gives a top-64 KLD of 0.03887
   and a top-1 of 93.35% (the base 16 GB entry, spec #503's gate leg of #514).
   Limits, on the `all` row of the scorer's table: `KLD top64` at most 0.04081
   (1.05 times the 5090's), `top-1` at least 92.85% (0.5 points under the
   5090's). A change that alters the 5090's
   numerics on this route records new 5090 figures in a finding first, and the
   limits follow them. (The limits of the FP16 band, 0.04016 and 92.92% from
   the first-light finding's 5090 figures of 0.03825 and 93.42%, gated the
   releases before 0.10.0; `IGNIS_MODEL_PREFILL_LINEAR=fp16
   IGNIS_MODEL_PREFILL_ATTENTION=fp16` still runs that route, one option away
   on the card, and is not the gate.)
2. **The leaf's tests**: built for `86;120a`, then `ctest -LE sm120a-only`.
   Every test passes. In `ignis_kernel_gdn_gating_proj_tests` the `budget`
   lines, and the `FALLBACK` lines that name, with the SM count or cap of
   their pass, the cases whose route's schedule the card cannot hold resident
   (#478, #602), are expected; a failure is not.
3. **Smoke**: a server started under `--profile auto` (on a 24 GB card,
   `rtx-24gb`, which turns DFlash2 and vision on; its `GET /v1/config` reports
   `prefill_linear` and `prefill_attention` as `int8`, the card their source)
   answers a greedy chat completion, a small image and a large image, each correctly: `Paris`, red,
   blue. The small image is the smallest the processor accepts: it upscales
   every image to the 65,536-pixel floor, so 256 patches at the vision tower
   and 64 tokens after the merge; record that count, the request's
   `media.vision_tokens` in the server's log. The tower's W8 shapes have no
   small-token route in the vendored dispatch (SIMT up to 16 tokens, the
   merger's up to 4 or 5, then `mma_r64_c128`), so no image reaches a kernel
   only the sm_120a set holds. The large image sits at the processor's item
   bound, 16,384 tokens (4096 x 4096 pixels, a merged token being 32 x 32),
   under the profile's `vision.max_tokens`. Then an **MTP load** (spec #618,
   #627): the server stopped and started again with `--spec-backend mtp`
   (vision on, as the profile has it; the profile's DFlash2 window is
   DFlash2's, so the head drafts at its default 7) answers the same greedy
   chat completion correctly, `Paris`. Its
   `ignis.runtime.decode_routes` line says `mtp_head_linear=ours`: the head's
   matrices on ignis's route for these cards (`kernel/src/w8_imma.h`), the
   vendored SIMT kernel for the rounds' few rows and the integer MMA for the
   prefill's and the commits'. No 8.x card was at hand when that route was
   written, and 0.11.0, 0.11.1 and 0.11.2 shipped without the gate: the next
   gate is its first run on one, and records its result. `crates/server/src/config/tests.rs`
   (`the_sm86_gates_mtp_smoke_is_an_mtp_load_under_the_24gb_profile`) holds the
   command to an MTP load under `rtx-24gb`.

The commands, in order:

```sh
# On the sm_86 card, from the release's checkout, the set ref27b-top64/ beside it
# (tools/kld-gate/README.md) and 32.5 GB free for the dump. ignis-server is the
# release candidate's; on Linux every cargo command here also needs
# CARGO_BUILD_TARGET=x86_64-unknown-linux-gnu.
export IGNIS_CUDA_ARCHITECTURES='86;120a'
ignis-server model download qwen3.8-27b-16g      # into ./models
# The dump under the GPU lock (make gpu-run), the switches reaching it from the environment.
IGNIS_MODEL_PREFILL_LINEAR=int8 IGNIS_MODEL_PREFILL_ATTENTION=int8 IGNIS_GDN_PREFILL=ours make gpu-run \
    CMD='cargo run --release -p ignis-core --features cuda --example span_logits -- models/qwen3_8_27b_trellis_sc30-v2.ninfer hq-e8-2b ref27b-top64/windows.json dump-sm86 1024'
python3 tools/kld-gate/score_top64.py ref27b-top64 dump-sm86 --json gate-sm86.json
```

```sh
bash kernel/build.sh            # kernel\build.ps1 on Windows: the whole project, tests included
ctest --test-dir kernel/build -LE sm120a-only --output-on-failure
```

```sh
ignis-server --profile auto      # its ignis.config.source line names rtx-24gb
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"model":"qwen3.8-27b","temperature":0,"enable_thinking":false,"max_tokens":64,"messages":[{"role":"user","content":"What is the capital of France? One word."}]}'
# Two solid-colour PNGs: 32 x 32 red, upscaled to the floor; 4096 x 4096 blue, the item bound.
python3 - <<'EOF'
import struct, zlib
def png(path, side, rgb):
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + bytes(rgb) * side) * side
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
png("small.png", 32, (220, 30, 30))
png("large.png", 4096, (30, 60, 220))
EOF
for image in small large; do
  printf '{"model":"qwen3.8-27b","temperature":0,"enable_thinking":false,"max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"What colour is this image? One word."},{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}}]}]}' \
    "$(base64 -w0 "$image.png")" > "$image.json"
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d "@$image.json"
done
# The MTP load, once the first server has stopped: the same greedy request.
ignis-server --profile auto --spec-backend mtp   # decode_routes: mtp_head_linear=ours
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"model":"qwen3.8-27b","temperature":0,"enable_thinking":false,"max_tokens":64,"messages":[{"role":"user","content":"What is the capital of France? One word."}]}'
```

The release binary is also checked to carry code for 8.6 and 12.0, whatever
list the build was given (`mk/cuda-build-check.sh --require`, in CI, #482).

The same check holds the `86` cubin to the full-rate rule (spec #503, #512): an
RTX 30 or RTX 40 card runs some tensor-core forms at half the rate of others, and
a kernel the sm_8x prefill work or the 27B's MTP head on those cards (#627) added
uses only the full-rate ones, INT8 and HMMA with an f16 accumulator, or the CUDA
cores alone. `mk/full-rate-kernels.txt` is the one place that lists
the kernels the rule names and the declared exceptions: #488's, the prompt prefill's, the older
sparse and dense attend kernels', the DFlash2 window attention's and the image kernels',
#642's, the vendored small-T attention over hq-e8-2b the target's decode
and the MTP head's rounds share, and #884's. The rule holds every kernel of the `86` cubin
(#948), listed or not: a kernel in no line is held as a `cuda` one, so a new kernel of any
source that holds a refused form fails the build by name, and only an `exempt` line leaves a kernel
as it is. The two prompt routes of spec #926 kept off 8.x by a guard in code (`score_mma_kernel`,
`pair_prompt_attend_kernel`) each have a `cuda` line, so the check holds the guard: their `86`
code carries no MMA. The check dumps the `sm_86` SASS with
`cuobjdump` (the CUDA toolkit's, wherever nvcc is) and refuses a kernel
that holds HMMA with an f32 accumulator, any BF16, TF32 or FP8/FP6/FP4 form, a
warpgroup or tensor-memory MMA or a form it does not know, or that holds no
integer MMA where the list asks for it; the refusal names the kernel and the
opcode. It also refuses a listed kernel that no binary carries (a rename must
not skip the rule) and a dump in which the negative control, the existing window
kernel's f32-accumulate form, passes: a check that cannot fail is not a pass.

The gate records correctness only: KLD, top-1, pass or fail per part, and the
small image's patch count. Never a speed, never a detail of the machine. The
same procedure, for contributors, is in
`docs/user/contributing/releases.md`.

### A new kernel and the full-rate rule

A kernel added to the sm_8x path joins the list in the same commit, with one line
in `mk/full-rate-kernels.txt`: its role (`mma` for a GEMM or band kernel, which
must hold integer MMA, or `cuda` for a kernel that runs on the CUDA cores), its
name without template arguments (every instantiation is held to the rule) and its
source file. A test in `crates/server/tests/server_cpu/cuda_build_recipes.rs` fails when a
file the list names declares a kernel it does not list, and when a listed kernel
is not in its file. A kernel that predates the rule and stays as it is takes an
`exempt` line whose comment names the issue that decided it, never a reason of
its own: #488's, #642's, #884's, Qwen4-35B-A3B's expert GEMMs, which #862
left as they are when it opened the model to these cards, and #986's, that model's
verify rounds past 8 rows, new kernels bound by their weights' arrival. A form the rule refuses is fixed in the
kernel, not excused in the list; the line is only for a kernel that must be present (`cuda`, `mma`), and the check refuses an unlisted one that holds a refused form with no line at all. A new route that needs a refused form and has no such decision, such as the tensor cores' fp32
accumulator, runs where the card's capability puts it outside the rule (`kernel/src/full_rate.h`, compute
capability 12.0 and up, where that accumulator measured half rate too; spec #926's prompt routes), keeps the route of before on 8.x, and compiles its
kernel's body for 12.0 and up alone, a trap in the 8.x code; the
kernel takes a `cuda` line, so the check holds that guard. The selftest (`make cuda-build-check-selftest`)
runs the whole rule on SASS text and needs no GPU or CUDA toolkit, and its passing dump follows the list, so a new line needs no selftest edit; to run the
check by hand on a build, `IGNIS_CUDA_ARCHITECTURES='86;120a' bash
mk/cuda-build-check.sh --require '86;120a' <binary>...`.

## Done means

1. every seam agreed for the change has its test (`/tdd`)
2. `cargo test` passes workspace-wide on CI, the `ci/<n>` run green on every
   host (machine-local skips allowed)
3. `cargo check --workspace --features cuda,logits-capture --tests` is
   clean (`make check CUDA=1`). The
   cuda-gated test targets (`#![cfg(feature = "cuda")]`) are the ones
   `cargo test` never compiles, so a signature change can leave them
   uncompilable and nothing says so until someone runs the GPU profile
   — which needs a free 5090 and so runs rarely. GitHub #132 did exactly
   that: it added a third argument to `apply_chat_template`, missed two
   call sites under `crates/server/tests/`, and blocked the next GPU
   profile outright (found and fixed in #119). This check costs ~30s,
   needs no GPU, and reports *every* broken site rather than stopping at
   the first — which is how the second of those two was found at all.
   `logits-capture` adds the one GPU test the profile never builds
   (`flash_next_rope_logits_gpu.rs`, bit-exact on the card that recorded
   its capture, ADR 0059), which nothing else would compile.
4. a change that touches the GPU: its tier of the GPU profile green on the
   commit `main` moves to, beside the green `ci/<n>` run: the minimal tier
   for a ticket or a small change, the quick tier for a spec's end, the full
   profile for a minor release or when the owner asks ("When each tier
   runs", above). Each takes the GPU lock and waits for it — preflight
   passed, `IGNIS_GPU_PROFILE=1` for the run — never a skip; a kernel change
   also needs `kernel/build.ps1` clean and the op tests its tier runs green. A change
   touches the GPU when one of its changed files is under `kernel/`, is a
   `*_gpu.rs` test, or is a Rust file that contains `feature = "cuda"`, so
   whoever lands it reads the answer off the diff, with no judgement: any
   line of output means the profile runs, none means it does not (#709).

   ```sh
   git diff --name-only main... | grep -E '^kernel/|_gpu\.rs$'
   git diff --name-only --diff-filter=d main... -- '*.rs' | xargs -r grep -l 'feature = "cuda"'
   ```

   `AGENTS.md`'s GPU rule applies: an agent whose own model is served from
   the card hands the run to the user.
