# Single entry point for the explicit GPU test profile (ADR 0006, GitHub #38).
#
# ADR 0006's Decision calls the guard "a preflight check in the bench/test
# harness" -- not a script a developer must remember to run standalone.
# `scripts/gpu-preflight.ps1` alone doesn't enforce that: nothing stops
# someone setting IGNIS_GPU_PROFILE=1 and running tests without ever running
# it. This script is the fix: it *is* the harness entry point -- it runs the
# preflight, and only sets IGNIS_GPU_PROFILE=1 and runs the GPU-gated work if
# the preflight passes. It stops nothing itself: run it on a card nothing else
# holds. Follow the runbook (docs/agents/testing.md): for a local agent this
# is the only command between stopping the engine that serves the agent and
# restarting it.
#
# crates/core has no FFI and no GPU access (GitHub #39 removed the flat-C-ABI
# surface), so the GPU itself can only be inspected from here. The guard is
# not merely conventional, though: the preflight records its pass in a marker
# file and ignis_core::gpu_profile refuses the profile without a recent one,
# so `$env:IGNIS_GPU_PROFILE = "1"; cargo test ... -- --ignored` by hand fails
# loudly instead of running un-preflighted. This script consumes the marker
# (deleted in the finally block below) so it authorizes exactly this run.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/gpu-profile.ps1
#   ... -ThresholdMiB 4096       # forwarded to gpu-preflight.ps1
#   ... -SkipKernelBuild         # skip the kernel leaf's build and op tests (Rust tests only)
#   ... -SkipCargoTests          # skip the cargo builds and stages (kernel leaf only)
#   ... -Test a_test,b_test      # only these #[ignore]d tests, in place of the stages
#   ... -WaitSeconds 900         # how long to wait for the GPU lock (default 900)
#   ... -Quick [-Base main] [-Skip a,b] [-DryRun]
#                                # the quick tier, chosen by the diff's areas (#892)
#   ... -Minimal [-Base main] [-Skip a,b] [-DryRun]
#                                # the minimal tier: one representative per touched area
#   ... -RunShort                # run even when the machine cannot host the run's tests now (#904)
#   ... -KeepStale               # keep the stale copies of the relinked test executables (#906)
#
# The builds come first, before the lock (#710): the kernel leaf with its op
# tests' executables and every test binary the run will start, each a stage
# of its own, timed. They need no card, so the card is not held while they
# compile (the Rust test binaries took 14 min of a run's locked time), and a
# build that fails ends the run before it takes the card. The stages after
# the lock build nothing.
#
# The GPU lock (mk/windows/gpulock.ps1, GitHub #707) is then taken and held
# for the rest of the run: while another process holds it the script waits up
# to -WaitSeconds, then fails naming the holder, before the preflight, so a
# marker another run owns is never touched. The preflight and the marker are
# then as without the lock.
#
# -Test: the single-test mode, for a ticket's own GPU tests. Each name is an
# #[ignore]d test's full name as `cargo test -- --list --ignored` prints it,
# the names separated by commas (one string through -File, as make passes
# it). The test targets that define each name, found in the sources
# (Get-NamedTestBuilds), are the ones built, listed and run, so one test
# builds its own binary, not every test binary of the workspace (#710); a
# name no source defines where it can be told builds the whole workspace's,
# as before. One listing checks that every name resolves (a name that matches
# nothing would otherwise pass with no test run), under the lock; then each
# runs alone, as stage 3 runs, its wall time reported like a stage's.
#
# -Quick: the quick tier (#892), for a spec's gates before its last one
# (docs/agents/testing.md, "The quick tier"). crates/gpu-plan's `gpu-plan`
# reads the diff against -Base's merge base (the working tree's changes and
# untracked files included) and mk/gpu-tests.txt, and prints the plan: the
# quick test files whose areas the diff touches and the canaries, as one
# `run <package> <binary>...` line per package, and the op tests to run, as
# `ctest none`, `ctest all` or `ctest <regex>`, under `#` lines that say why.
# -Skip names test files a gate already ran on this tree, by binary or path.
# The builds come first, as below: the kernel leaf when CTest runs, and each
# package's test binaries; under the lock, CTest, the CPU oracle when the plan
# names it, and each package's binaries serialized as stage 3 runs, every one
# run however an earlier one ended and the stage failing with the first
# failure's code. -DryRun prints the plan and the commands and leaves before
# any build, the lock and the preflight: it touches no GPU.
#
# -Minimal: the minimal tier (#892), run as -Quick runs, from `gpu-plan
# --minimal`'s plan: the canaries, one representative per area the diff
# touches (every area's for a path no area claims), the quick files the diff
# changes, and CTest's prefixes of the touched kernel areas, a smoke set in
# place of every op test (docs/agents/testing.md, "The quick tier").
#
# Three stages, each timed and reported at the end (GitHub #135):
#   1. kernel/build.ps1 -Test          the leaf's own op tests (CTest)
#   2. cpu f64 layer oracle            CPU-only, full libtest parallelism
#   3. gpu tests (serialized)          --ignored, --test-threads=1 (ADR 0006)
# Stage 2 touches no GPU, so it does not belong inside stage 3's serialization;
# stage 3 skips it by name.
#
# Every cargo run of a test is read line by line on its way out (#710), so the
# end of the run reports each test binary's wall time, its tests and its
# loads, and the slowest tests with theirs. Under the profile each step of a
# model load prints an `ignis.gpu_profile.load:` line with its own seconds:
# ignis_artifact::materialize one for each artifact file it places, a model's
# construction (its leaf, its experts, its pool and graphs) the rest, so a
# binary's load seconds are the lines' sum. A load is the line that names
# `model=`, with the load's configuration: a load whose configuration an
# earlier load of the binary had is a repeat, and a configuration an earlier
# binary loaded counts once in the binary's `earlier`.
#
# The machine paths come first of all (GitHub #894): each variable
# mk/gpu-profile-paths.txt lists that the run's tests read (a -Test run's
# targets, the kernel leaf's tests, the crates' sources) and the environment
# lacks is named, and the run ends before it builds or takes the lock: a test
# that finds no file at its path fails under the profile. `make gpu-profile`
# exports the ones local.mk sets; a run of this script by hand needs them in
# its environment.
#
# The machine comes last before the lock (#904): `gpu-plan --environment`
# prints what the run's test files ask of it beside the card (the `needs`
# lines of mk/gpu-tests.txt: host RAM for a Flash-Next load through the
# server, free space on the KV-disk test volume), each with the library's
# margin, against what it has now, and a run a file of which asks more ends
# there, naming each such file and by how much, the lock not taken: under the
# profile a test the machine cannot host fails, it never skips. The files are
# the tier's plan's, a -Test run's targets, or the manifest's every one; a run
# with -SkipCargoTests has none. -RunShort (RUN_SHORT=1 through make) prints
# the same and runs anyway. -DryRun prints the verdict too. A tree without
# mk/gpu-tests.txt (the selftest's stand-in) declares no need.
#
# The stale copies go after the builds (#906): cargo never deletes an old
# artifact, so once the dependency graph under a warm worktree changes every
# test executable relinks under a new hash and its old copy stays in deps/
# with its .pdb (a target of 150 GB grew to 310 GB and filled the disk).
# Each build reports what it built or found fresh (--message-format=
# json-render-diagnostics, the messages on the console as before), and
# `gpu-plan --sweep` deletes the other copies of those executables, each
# unit's (crates/gpu-plan/src/sweep.rs), and the stale units' incremental
# directories, printing what it freed.
# -KeepStale (KEEP_STALE=1 through make) keeps them; a sweep that fails ends
# nothing.
#
# Every cargo call of the run has CARGO_INCREMENTAL=0 unless the caller set
# its own, which wins (#906): a profile's build is one-shot, so cargo's
# incremental state buys it nothing, and on 2026-12-08 a GPU worktree's
# target/.../debug/incremental reached about 180 GB and filled the disk. The
# setting is the run's alone: the finally block takes it back.
#
# Exit codes: 1 if a machine path the run's tests read is unset, the machine
# cannot host the run's tests (without -RunShort), the lock
# stays held past the wait, the preflight refuses (its own message says why)
# or a -Test name does not resolve; otherwise
# the exit code of the first stage that fails, the builds included, or 0 if
# all pass. IGNIS_GPU_PROFILE is always cleared before this script exits,
# pass or fail, and the lock freed.

param(
    [int]$ThresholdMiB = 8192,
    [switch]$SkipKernelBuild,
    [switch]$SkipCargoTests,
    [string[]]$Test = @(),
    [int]$WaitSeconds = 900,
    [switch]$Quick,
    [switch]$Minimal,
    [string]$Base = "main",
    [string[]]$Skip = @(),
    [switch]$DryRun,
    [switch]$RunShort,
    [switch]$KeepStale
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Repository = Split-Path -Parent $ScriptDir
# The preflight's pass marker (see gpu-preflight.ps1): this run consumes it,
# so it must not outlive the run and authorize a later un-preflighted one.
$MarkerPath = Join-Path $env:TEMP "ignis-gpu-preflight.ok"

# The CPU-only f64 layer oracle (GitHub #56). It reads the stored weights
# through a memory map and evaluates them on the CPU -- no CUDA call at all --
# so it runs as its own stage at libtest's default parallelism instead of
# adding its wall time to the serialized GPU sweep below, which it never
# needed (GitHub #135). The sweep skips it by name.
$CpuOracleTest = "gqa_and_gdn_references_cover_two_tokens"
$CpuOracleBuild = @("-p", "ignis-artifact", "--features", "cuda", "--test", "layer_reference_real")

# The `--ignored` tests that touch no GPU, which the sweep skips by name too:
# ignis-server's eleven dictations through the route on the CPU (they need the
# study disk, spec speech/03) and the speech catalog's download (about 1 GB
# from Hugging Face), and ignis-artifact's hash of the Flash-Next artifact's
# expert bytes (about 160 s over 71.8 GB), which guards the artifact, not the
# code, and runs after each conversion or pack of it instead (GitHub #901).
# Each binary has a test that its leg's name is listed here, so a rename
# cannot put it back in the sweep.
$NotGpuLegs = @(
    "the_eleven_dictations_through_the_real_route_at_real_time_pace",
    "the_smallest_speech_entry_downloads_and_verifies_against_its_pins",
    "the_diarizer_adapter_steps_the_crates_stream_on_its_own_pool",
    "the_diarizer_keeps_up_with_a_conversation_at_real_time_pace",
    "every_item_of_the_conversations_sends_its_text_whole_at_its_end",
    "a_long_monologue_keeps_its_live_text_with_speakers_on",
    "real_flash_next_expert_bytes_are_the_converters",
    "the_nvfp4_files_dflash2_drafter_opens_from_the_file"
)

# Stage 3's cargo flags, which -Test shares (each is explained at stage 3
# below): the build's, which -Test's listing takes too so that nothing is
# built twice, and the run's.
$SweepBuild = @("--workspace", "--exclude", "ignis-speech", "--features", "cuda")
$SweepRun = @("--test-threads=1", "--nocapture")

# Per-stage wall time (GitHub #135): the profile's cost is the point of this
# script, so it reports where the time went instead of leaving the reader to
# add up per-test output.
$Timings = [ordered]@{}

# A GPU-gated step that failed: report it and leave with its own exit code
# (not a flattened 1 -- the caller wants to know which code came back). The
# error is not terminating: under "Stop" it would end the script, exit 1,
# before the exit below.
function FailWithCode([string]$What, [int]$Code) {
    Write-Error "GPU profile: $What failed (exit $Code)." -ErrorAction Continue
    exit $Code
}

# Run one stage, record its wall time, and fail the run with the stage's own
# exit code. The timing is recorded before the failure check, so a failed run
# still reports how long the stage took.
function Invoke-Stage([string]$Name, [scriptblock]$Body) {
    Write-Host "GPU profile: $Name"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & $Body
    $code = $LASTEXITCODE
    $watch.Stop()
    $script:Timings[$Name] = $watch.Elapsed.TotalSeconds
    Write-Host ("GPU profile: {0} -- {1:N1}s" -f $Name, $watch.Elapsed.TotalSeconds)
    if ($code -ne 0) { FailWithCode $Name $code }
}

function Write-StageSummary {
    if ($script:Timings.Count -eq 0) { return }
    Write-Host ""
    Write-Host "GPU profile: stage wall time"
    foreach ($name in $script:Timings.Keys) {
        Write-Host ("  {0,10:N1}s  {1}" -f $script:Timings[$name], $name)
    }
    $total = ($script:Timings.Values | Measure-Object -Sum).Sum
    Write-Host ("  {0,10:N1}s  total" -f $total)
}

# What the cargo runs of tests said, line by line (#710): each test binary
# (cargo's `Running` line opens it, the next binary, cargo's `Doc-tests` or
# the run's end closes it, not its `test result:` line, which a test that
# runs itself again in a child process, as attention_set_cost_gpu does,
# prints in the middle of its own), each test in it (libtest's
# `test <name> ... ` line, which it prints as the test starts under
# --test-threads=1; the child's line of the same test counted once) and the
# loads each made. Times are this script's clock at each line's arrival, but
# a test's start: libtest ends its `test <name> ... ` with no newline, so the
# line arrives with the test's first output, or its `ok` at its end, and the
# test starts at the arrival of the line before it, the previous test's end.
$Clock = [Diagnostics.Stopwatch]::StartNew()
$Binaries = New-Object System.Collections.Generic.List[object]
$TestRows = New-Object System.Collections.Generic.List[object]
$OpenBinary = $null
$OpenTest = $null
$LastLineAt = 0.0
# Each load configuration the run has loaded, and the binary that loaded it first.
$LoadedConfigs = @{}

function Close-OpenTest([double]$Now) {
    if ($script:OpenTest) { $script:OpenTest.Seconds = $Now - $script:OpenTest.Start }
    $script:OpenTest = $null
}

function Close-OpenBinary([double]$Now) {
    Close-OpenTest $Now
    if ($script:OpenBinary) { $script:OpenBinary.Seconds = $Now - $script:OpenBinary.Start }
    $script:OpenBinary = $null
}

function Measure-Line([string]$Line) {
    $now = $script:Clock.Elapsed.TotalSeconds
    $before = $script:LastLineAt
    $script:LastLineAt = $now
    # Read without colours, should cargo or a test print them into the pipe.
    $Line = $Line -replace '\x1b\[[0-9;]*m', ''
    if ($Line -match '^\s+Running (\S.*) \((.+)\)\s*$') {
        Close-OpenBinary $now
        # The binary's target, its hash dropped: `round_identity_gpu`, or
        # `ignis_core (unit tests)` for a library's own tests.
        $name = [IO.Path]::GetFileNameWithoutExtension($Matches[2]) -replace '-[0-9a-f]+$', ''
        if ($Matches[1] -like 'unittests *') { $name += ' (unit tests)' }
        $script:OpenBinary = [pscustomobject]@{ Name = $name; Start = $now; Seconds = 0.0; Tests = 0; Loads = 0; LoadSeconds = 0.0
            Repeats = 0; Earlier = 0; Configs = @{} }
        $script:Binaries.Add($script:OpenBinary)
    } elseif ($Line -match '^\s+Doc-tests ') {
        Close-OpenBinary $now
    } elseif ($script:OpenBinary -and $Line -match '^test (\S+) \.\.\. ' -and -not ($script:OpenTest -and $script:OpenTest.Name -eq $Matches[1])) {
        Close-OpenTest $before
        $script:OpenBinary.Tests++
        $script:OpenTest = [pscustomobject]@{ Name = $Matches[1]; Binary = $script:OpenBinary.Name; Start = $before; Seconds = 0.0; Loads = 0 }
        $script:TestRows.Add($script:OpenTest)
    }
    # Anywhere in a line: a test's output that ends without a newline puts
    # what follows on its line.
    if ($script:OpenBinary -and $Line -match 'ignis\.gpu_profile\.load: (.*?) ?\bseconds=([0-9.]+)') {
        $config = $Matches[1]
        $script:OpenBinary.LoadSeconds += [double]::Parse($Matches[2], [Globalization.CultureInfo]::InvariantCulture)
        if ($config -match '(^| )model=') {
            $script:OpenBinary.Loads++
            if ($script:OpenTest) { $script:OpenTest.Loads++ }
            if ($script:OpenBinary.Configs.ContainsKey($config)) {
                $script:OpenBinary.Repeats++
            } else {
                $script:OpenBinary.Configs[$config] = $true
                $first = $script:LoadedConfigs[$config]
                if (-not $first) { $script:LoadedConfigs[$config] = $script:OpenBinary.Name }
                elseif ($first -ne $script:OpenBinary.Name) { $script:OpenBinary.Earlier++ }
            }
        }
    }
}

# One cargo run of tests, its output read through Measure-Line on its way out.
# cmd merges cargo's stderr (its `Running` lines, the tests' stderr, the load
# lines) into its stdout in the order they were written; PowerShell 5.1 would
# make each stderr line an error record, a terminating one under "Stop", and
# read the two streams apart. $LASTEXITCODE is then cargo's. The arguments go
# through cmd's command line, so only plain ones are taken.
function Invoke-MeasuredCargo([string[]]$CargoArguments) {
    foreach ($argument in $CargoArguments) {
        if ($argument -notmatch '^[A-Za-z0-9_:=.,/\\-]+$') { throw "GPU profile: '$argument' cannot be passed to cargo through cmd" }
    }
    $saved = [Console]::OutputEncoding
    try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false } catch { }
    try {
        & $env:ComSpec /d /c ("cargo " + ($CargoArguments -join ' ') + " 2>&1") | ForEach-Object {
            $line = [string]$_
            Measure-Line $line
            Write-Host $line
        }
    } finally {
        Close-OpenBinary $script:Clock.Elapsed.TotalSeconds
        try { [Console]::OutputEncoding = $saved } catch { }
    }
}

function Write-TestSummary {
    $ran = @($script:Binaries | Where-Object { $_.Tests -gt 0 -or $_.LoadSeconds -gt 0 })
    if ($ran.Count -eq 0) { return }
    Write-Host ""
    Write-Host "GPU profile: wall time per test binary, slowest first (loads: the load lines naming model=; repeat: a load of a configuration the binary loaded before it; earlier: a configuration an earlier binary loaded; load s: all its load lines' seconds)"
    Write-Host ("  {0,10}  {1,5}  {2,5}  {3,6}  {4,7}  {5,8}  {6}" -f 'seconds', 'tests', 'loads', 'repeat', 'earlier', 'load s', 'binary')
    foreach ($binary in ($ran | Sort-Object Seconds -Descending)) {
        Write-Host ("  {0,10:N1}  {1,5}  {2,5}  {3,6}  {4,7}  {5,8:N1}  {6}" -f $binary.Seconds, $binary.Tests, $binary.Loads, $binary.Repeats, $binary.Earlier, $binary.LoadSeconds, $binary.Name)
    }
    $seconds = ($ran | Measure-Object -Property Seconds -Sum).Sum
    $loads = ($ran | Measure-Object -Property Loads -Sum).Sum
    $repeats = ($ran | Measure-Object -Property Repeats -Sum).Sum
    $earlier = ($ran | Measure-Object -Property Earlier -Sum).Sum
    $loadSeconds = ($ran | Measure-Object -Property LoadSeconds -Sum).Sum
    Write-Host ("  {0,10:N1}  {1,5}  {2,5}  {3,6}  {4,7}  {5,8:N1}  {6} binaries" -f $seconds, $script:TestRows.Count, $loads, $repeats, $earlier, $loadSeconds, $ran.Count)
    Write-Host ""
    Write-Host "GPU profile: the slowest tests"
    Write-Host ("  {0,10}  {1,5}  {2}" -f 'seconds', 'loads', 'binary: test')
    foreach ($row in ($script:TestRows | Sort-Object Seconds -Descending | Select-Object -First 25)) {
        Write-Host ("  {0,10:N1}  {1,5}  {2}: {3}" -f $row.Seconds, $row.Loads, $row.Binary, $row.Name)
    }
}

# -Test's builds (#710): for each named test, the test targets whose sources
# define it (`fn <its last path segment>`), grouped by package, each group the
# flags of one cargo run (`-p <package> --features cuda --test <file>...`, or
# `--lib` for a test in a library's sources). $null where a name is found in
# no such target, or in a binary's source or a package without the `cuda`
# feature, whose build the workspace's feature set decides: then the whole
# workspace's build, as before. Either way the listing decides whether each
# name is an #[ignore]d test. ignis-speech is left out, as stage 3 leaves it.
function Get-NamedTestBuilds([string[]]$Names) {
    $crates = Join-Path $Repository 'crates'
    if (-not (Test-Path $crates)) { return $null }
    $targets = [ordered]@{}
    $perName = [ordered]@{}
    $files = New-Object System.Collections.Generic.List[string]
    foreach ($name in $Names) {
        $pattern = '\bfn\s+' + [regex]::Escape(($name -split '::')[-1]) + '\s*[<(]'
        $packages = New-Object System.Collections.Generic.List[string]
        foreach ($crate in Get-ChildItem -Directory $crates) {
            $manifest = Join-Path $crate.FullName 'Cargo.toml'
            if (-not (Test-Path $manifest)) { continue }
            $package = (Select-String -Path $manifest -Pattern '^name\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
            if ($package -eq 'ignis-speech') { continue }
            $tests = @(Get-ChildItem (Join-Path $crate.FullName 'tests') -Filter *.rs -File -ErrorAction SilentlyContinue |
                Where-Object { Select-String -LiteralPath $_.FullName -Pattern $pattern -Quiet })
            $sources = @(Get-ChildItem (Join-Path $crate.FullName 'src') -Filter *.rs -File -Recurse -ErrorAction SilentlyContinue |
                Where-Object { Select-String -LiteralPath $_.FullName -Pattern $pattern -Quiet })
            if ($tests.Count -eq 0 -and $sources.Count -eq 0) { continue }
            $binary = @($sources | Where-Object { $_.Name -eq 'main.rs' -or $_.FullName -match '[\\/]src[\\/]bin[\\/]' }).Count -gt 0
            if ($binary -or -not (Select-String -Path $manifest -Pattern '^cuda\s*=' -Quiet)) { return $null }
            if (-not $targets.Contains($package)) { $targets[$package] = New-Object System.Collections.Generic.List[string] }
            foreach ($file in $tests) {
                $flag = "--test $($file.BaseName)"
                if (-not $targets[$package].Contains($flag)) { $targets[$package].Add($flag) }
            }
            if ($sources.Count -gt 0 -and -not $targets[$package].Contains('--lib')) { $targets[$package].Add('--lib') }
            foreach ($file in $tests + $sources) { if (-not $files.Contains($file.FullName)) { $files.Add($file.FullName) } }
            $packages.Add($package)
        }
        if ($packages.Count -eq 0) { return $null }
        $perName[$name] = $packages
    }
    $groups = [ordered]@{}
    foreach ($package in $targets.Keys) {
        $flags = @('-p', $package, '--features', 'cuda')
        foreach ($target in $targets[$package]) { $flags += @($target -split ' ') }
        $groups[$package] = $flags
    }
    @{ Groups = $groups; PerName = $perName; Files = $files }
}

# The machine paths (MACHINE_PATHS, mk/config.mk) the run's tests read that
# the environment lacks (GitHub #894): of the ones mk/gpu-profile-paths.txt
# lists, those $Files name, or all of them where $Files is $null.
function Get-MissingMachinePaths($Files) {
    $listed = @(Get-Content (Join-Path $Repository 'mk/gpu-profile-paths.txt') |
        ForEach-Object { ($_ -split '#')[0].Trim() } | Where-Object { $_ })
    $read = if ($null -eq $Files) { $listed } elseif (@($Files).Count -eq 0) { @() } else {
        @($listed | Where-Object { Select-String -LiteralPath $Files -Pattern "\b$_\b" -Quiet })
    }
    @($read | Where-Object { -not [Environment]::GetEnvironmentVariable($_) })
}

$Test = @($Test | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$Skip = @($Skip | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
if ($Quick -and $Minimal) {
    Write-Error "GPU profile: -Quick and -Minimal are two tiers: pass one." -ErrorAction Continue
    exit 2
}
# The minimal tier runs as the quick one does, from its own plan.
$Tier = if ($Minimal) { 'minimal' } else { 'quick' }
if ($Minimal) { $Quick = $true }
if ($Quick -and $Test.Count -gt 0) {
    Write-Error "GPU profile: -$Tier and -Test are two modes: pass one." -ErrorAction Continue
    exit 2
}
if (-not $Quick -and ($DryRun -or $Skip.Count -gt 0)) {
    Write-Error "GPU profile: -DryRun and -Skip belong to -Quick or -Minimal." -ErrorAction Continue
    exit 2
}
# The executables the builds before the lock reported (#906), for the sweep
# of their stale copies, and their libraries (each rlib and rmeta), whose
# units' incremental directories stay too: one build, its report read on the
# way out. Its messages and a failed build's errors reach the console as
# without the report; stdout carries the JSON alone.
$Built = New-Object System.Collections.Generic.List[string]
function Invoke-ReportedBuild([string[]]$Flags) {
    & cargo test @Flags --no-run --message-format=json-render-diagnostics | ForEach-Object {
        $line = [string]$_
        if ($line -match '"executable":"((?:[^"\\]|\\.)+)"') { $script:Built.Add(($Matches[1] -replace '\\\\', '\')) }
        foreach ($library in [regex]::Matches($line, '"((?:[^"\\]|\\.)+-[0-9a-f]{16}\.r(?:lib|meta))"')) { $script:Built.Add(($library.Groups[1].Value -replace '\\\\', '\')) }
    }
}

$What = if ($Test.Count -gt 0) { "gpu-profile -Test $($Test -join ',')" } elseif ($Minimal) { "gpu-profile -Minimal -Base $Base" } elseif ($Quick) { "gpu-profile -Quick -Base $Base" } else { "gpu-profile" }
$Hold = $null

# -Quick's plan (#892), read into the commands the run makes, which -DryRun
# prints: the builds before the lock, then CTest's arguments (or $null), the
# CPU oracle's when the plan names its binary, and one serialized run per
# package, each with stage 3's flags and skips, then one per narrowed file
# under its env (K=V pairs, set for that run alone).
function Get-QuickPlan {
    $planArguments = @('--base', $Base)
    if ($Minimal) { $planArguments = @('--minimal') + $planArguments }
    if ($Skip.Count -gt 0) { $planArguments += @('--skip', ($Skip -join ',')) }
    $script:PlanArguments = $planArguments
    $text = @(& cargo run --quiet -p ignis-gpu-plan --bin gpu-plan -- @planArguments)
    if ($LASTEXITCODE -ne 0) { FailWithCode "the $Tier tier's plan (gpu-plan)" $LASTEXITCODE }
    $plan = [pscustomobject]@{ Text = $text; Kernel = $false; Ctest = $null; Oracle = $false; Builds = @(); Runs = @() }
    $skips = @("--skip", $CpuOracleTest)
    foreach ($leg in $NotGpuLegs) { $skips += @("--skip", $leg) }
    foreach ($line in $text) {
        if ($line -eq '' -or $line.StartsWith('#')) { continue }
        if ($line -match '^ctest (\S+)$') {
            if ($Matches[1] -ne 'none' -and -not $SkipKernelBuild) {
                $plan.Kernel = $true
                $plan.Ctest = @('--test-dir', (Join-Path $Repository 'kernel\build'), '--output-on-failure')
                if ($Matches[1] -ne 'all') { $plan.Ctest += @('-R', $Matches[1]) }
            }
        } elseif ($line -match '^run (\S+) (.+)$' -and -not $SkipCargoTests) {
            $flags = @('-p', $Matches[1], '--features', 'cuda')
            foreach ($binary in ($Matches[2] -split ' ')) {
                # The CPU oracle runs as its own stage, at full parallelism.
                if ($binary -eq 'layer_reference_real') { $plan.Oracle = $true } else { $flags += @('--test', $binary) }
            }
            if ($flags.Count -eq 4) { continue }
            $plan.Builds += , $flags
            $plan.Runs += [pscustomobject]@{ Env = @(); Arguments = @('test') + $flags + @('--no-fail-fast', '--', '--ignored') + $SweepRun + $skips }
        } elseif ($line -match '^narrow (\S+) (\S+) (.+)$') {
            if ($SkipCargoTests) { continue }
            $flags = @('-p', $Matches[1], '--features', 'cuda', '--test', $Matches[2])
            $plan.Builds += , $flags
            $plan.Runs += [pscustomobject]@{ Env = @($Matches[3] -split ' '); Arguments = @('test') + $flags + @('--no-fail-fast', '--', '--ignored') + $SweepRun + $skips }
        } elseif ($line -notmatch '^run ') {
            FailWithCode "the $Tier tier's plan (a line it does not know: $line)" 2
        }
    }
    if ($plan.Oracle) { $plan.Builds = @(, $CpuOracleBuild) + $plan.Builds }
    $plan
}

# What the run's test files ask of the machine against what it has now
# (#904), printed: gpu-plan's exit code, 3 where a file asks more than it has.
function Invoke-EnvironmentCheck([string[]]$Arguments) {
    if (-not (Test-Path (Join-Path $Repository 'mk/gpu-tests.txt'))) { return 0 }
    $text = @(& cargo run --quiet -p ignis-gpu-plan --bin gpu-plan -- --environment @Arguments)
    $code = $LASTEXITCODE
    $text | ForEach-Object { Write-Host $_ }
    $code
}

# CTest as the kernel's build found it: kernel/build.ps1 runs `ctest` after
# importing the MSVC environment, which can be what puts it on PATH.
function Get-Ctest {
    $cache = Join-Path $Repository 'kernel\build\CMakeCache.txt'
    if (Test-Path $cache) {
        $line = Select-String -Path $cache -Pattern '^CMAKE_CTEST_COMMAND:[A-Z]+=(.+)$' | Select-Object -First 1
        if ($line) { return $line.Matches[0].Groups[1].Value }
    }
    'ctest'
}

Push-Location $Repository
try {
    # No incremental state unless the caller asked for its own (#906): taken
    # back below, should the run share the caller's process (`&` by hand).
    $IncrementalOff = -not $env:CARGO_INCREMENTAL
    if ($IncrementalOff) { $env:CARGO_INCREMENTAL = "0" }

    if ($Quick) {
        $QuickPlan = Get-QuickPlan
        $QuickPlan.Text | ForEach-Object { Write-Host $_ }
        if ($DryRun) {
            Write-Host "GPU profile: dry run -- the builds, before the lock:"
            if ($QuickPlan.Kernel) { Write-Host "  kernel/build.ps1" }
            foreach ($build in $QuickPlan.Builds) { Write-Host "  cargo test $($build -join ' ') --no-run" }
            Write-Host "GPU profile: dry run -- under the lock, after the preflight:"
            if ($QuickPlan.Ctest) { Write-Host "  $(Get-Ctest) $($QuickPlan.Ctest -join ' ')" }
            if ($QuickPlan.Oracle) { Write-Host "  cargo test $($CpuOracleBuild -join ' ') -- --ignored --nocapture" }
            foreach ($run in $QuickPlan.Runs) { Write-Host "  $(($run.Env + @('cargo') + $run.Arguments) -join ' ')" }
            if (-not $SkipCargoTests) {
                $code = Invoke-EnvironmentCheck $script:PlanArguments
                if ($code -eq 3) { Write-Host "GPU profile: dry run -- the machine cannot host the run's tests now (above): the run would end here, before the lock, without -RunShort (RUN_SHORT=1)." }
                elseif ($code -ne 0) { FailWithCode "the machine's check (gpu-plan --environment)" $code }
            }
            Write-Host "GPU profile: dry run -- nothing built, the GPU lock and the card untouched."
            exit 0
        }
    }

    # The machine paths the run's tests read, before the builds and the lock
    # (GitHub #894): a -Test run's targets (all of them where a name is found
    # in none), the stages' trees where one is skipped, else every one listed.
    $Named = if ($Test.Count -gt 0) { Get-NamedTestBuilds $Test } else { $null }
    $RunFiles = $null
    if ($Named) {
        $RunFiles = @($Named.Files)
    } elseif ($Test.Count -eq 0 -and ($SkipKernelBuild -or $SkipCargoTests)) {
        $RunFiles = @()
        if (-not $SkipKernelBuild) {
            $RunFiles += @(Get-ChildItem (Join-Path $Repository 'kernel/tests') -Recurse -File |
                Where-Object { $_.FullName -notmatch '[\\/]fixtures[\\/]' } | ForEach-Object { $_.FullName })
        }
        if (-not $SkipCargoTests) {
            $RunFiles += @(Get-ChildItem (Join-Path $Repository 'crates') -Recurse -File -Filter *.rs |
                Where-Object { $_.FullName -notmatch '[\\/]crates[\\/]speech[\\/]' } | ForEach-Object { $_.FullName })
        }
    }
    $Missing = Get-MissingMachinePaths $RunFiles
    if ($Missing.Count -gt 0) {
        Write-Error ("GPU profile: the run's tests read {0}, unset here. Set each in local.mk (local.mk.example says what it names) and run the profile through make (make gpu-profile), which exports them -- nothing built, the GPU lock not taken." -f ($Missing -join ', '))
        exit 1
    }

    # The builds, before the lock (#710): none of them needs the card.
    if ($Quick) {
        if ($QuickPlan.Kernel) {
            Invoke-Stage "kernel leaf build" {
                & (Join-Path $Repository "kernel/build.ps1")
            }
        }
        if ($QuickPlan.Builds.Count -gt 0) {
            Invoke-Stage "cargo test build" {
                foreach ($build in $QuickPlan.Builds) {
                    Invoke-ReportedBuild $build
                    if ($LASTEXITCODE -ne 0) { return }
                }
            }
        }
    } elseif ($Test.Count -gt 0) {
        # The sweep's build and flags, narrowed to the named tests' targets.
        if ($Named) {
            $Builds = @($Named.Groups.Values)
        } else {
            $Builds = @(, $SweepBuild)
        }
        Invoke-Stage "build the named tests" {
            foreach ($build in $Builds) {
                Invoke-ReportedBuild $build
                if ($LASTEXITCODE -ne 0) { return }
            }
        }
    } else {
        if (-not $SkipKernelBuild) {
            # The leaf and its op tests' executables; stage 1 runs them.
            Invoke-Stage "kernel leaf build" {
                & (Join-Path $Repository "kernel/build.ps1")
            }
        }
        if (-not $SkipCargoTests) {
            Invoke-Stage "cargo test build" {
                Invoke-ReportedBuild $CpuOracleBuild
                if ($LASTEXITCODE -ne 0) { return }
                Invoke-ReportedBuild $SweepBuild
            }
            # Stage 3 excludes the CPU oracle by test-name string, which
            # couples this script to a Rust fn name. A rename would silently
            # put the oracle back inside the serialization -- the exact cost
            # #135 removed, with nothing to signal it -- so check the name
            # still resolves before relying on it.
            $listed = & cargo test @CpuOracleBuild -- --list
            if ($LASTEXITCODE -ne 0) { FailWithCode "listing the CPU oracle's tests" $LASTEXITCODE }
            if (($listed -join "`n") -notmatch [regex]::Escape($CpuOracleTest)) {
                Write-Error ("GPU profile: '{0}' is no longer a test in layer_reference_real, so stage 3's --skip would stop matching and re-run the CPU oracle inside the serialized sweep. Update the CpuOracleTest variable in this script." -f $CpuOracleTest)
                exit 1
            }
        }
    }

    # The stale copies of what the builds relinked (#906), before the lock:
    # gpu-plan deletes the copies of each reported unit the builds did not
    # report and prints the files and GB it freed.
    if ($Built.Count -gt 0 -and -not $KeepStale) {
        $BuiltList = Join-Path $env:TEMP "ignis-gpu-profile-built-$PID.txt"
        [IO.File]::WriteAllLines($BuiltList, [string[]]$Built)
        try {
            & cargo run --quiet -p ignis-gpu-plan --bin gpu-plan -- --sweep --built $BuiltList
            if ($LASTEXITCODE -ne 0) { Write-Host "GPU profile: the sweep of the stale copies failed (exit $LASTEXITCODE): the run goes on, the target keeps them." }
        } finally {
            Remove-Item $BuiltList -ErrorAction SilentlyContinue
        }
    }

    # The machine, last before the lock (#904): the run's files' needs
    # against what it has now. A run with no cargo stage has none.
    if (-not $SkipCargoTests) {
        $environment = if ($Quick) { $script:PlanArguments } elseif ($Named) { @('--files', ($Named.Files -join ',')) } else { @('--all') }
        $code = Invoke-EnvironmentCheck $environment
        if ($code -eq 3 -and $RunShort) {
            Write-Host "GPU profile: -RunShort: running although the machine cannot host the run's tests now (above): the files named there will fail."
        } elseif ($code -eq 3) {
            # On stdout, as a -Test name's refusal: an error record would wrap the line.
            Write-Host "GPU profile: the machine cannot host the run's tests now (above): free what they ask, or run anyway with RUN_SHORT=1 (-RunShort) -- the GPU lock not taken."
            exit 1
        } elseif ($code -ne 0) {
            FailWithCode "the machine's check (gpu-plan --environment)" $code
        }
    }

    # The lock: a wait that runs out leaves before the preflight. Held from
    # here to the finally block below.
    . (Join-Path $Repository "mk\windows\gpulock.ps1")
    try {
        $Hold = Lock-Gpu -Command $What -WaitSeconds $WaitSeconds
    } catch {
        Write-Host $_.Exception.Message
        Write-Error "GPU profile: the GPU lock is held (see above) -- not running the GPU profile."
        exit 1
    }

    # A refusal is a terminating error of the preflight's own: the finally
    # block frees the lock before it ends this script.
    & (Join-Path $ScriptDir "gpu-preflight.ps1") -ThresholdMiB $ThresholdMiB
    if ($LASTEXITCODE -ne 0) {
        Write-Error "GPU profile: preflight refused (see above) -- not running the GPU profile."
        exit 1
    }

    $env:IGNIS_GPU_PROFILE = "1"
    Write-Host "GPU profile: preflight passed -- running the profile."

    if ($Test.Count -gt 0) {
        # One listing that each name resolves, under the lock as the runs are:
        # it starts the test binaries, whose `*_gpu-*` names the GPU guard of
        # anyone else's `make start` or `make gpu-run` refuses on.
        $listed = foreach ($build in $Builds) {
            & cargo test @build -- --list --ignored --exact @Test
            if ($LASTEXITCODE -ne 0) { FailWithCode "listing the named tests" $LASTEXITCODE }
        }
        foreach ($GpuTest in $Test) {
            if (@($listed) -notcontains "${GpuTest}: test") {
                Write-Host "GPU profile: no #[ignore]d test is named '$GpuTest' (cargo test -- --list --ignored --exact): not running the named tests."
                exit 1
            }
        }
        # $GpuTest, not $Name: the block runs inside Invoke-Stage, whose $Name
        # is the stage's. Each name runs in the targets that define it.
        foreach ($GpuTest in $Test) {
            # Assigned in each branch: an if's output would unroll the array of runs.
            if ($Named) { $runs = @($Named.PerName[$GpuTest] | ForEach-Object { , $Named.Groups[$_] }) } else { $runs = @(, $SweepBuild) }
            Invoke-Stage "gpu test $GpuTest" {
                foreach ($run in $runs) {
                    Invoke-MeasuredCargo (@('test') + $run + @('--no-fail-fast', '--', '--ignored', '--exact') + $SweepRun + @($GpuTest))
                    if ($LASTEXITCODE -ne 0) { return }
                }
            }
        }
        Write-Host "GPU profile: done. If you stopped the engine that serves your agent, restart it now (runbook step 3, docs/agents/testing.md)."
        exit 0
    }

    if ($Quick) {
        if ($QuickPlan.Ctest) {
            $ctest = Get-Ctest
            Invoke-Stage "ctest (the $Tier tier's op tests)" {
                & $ctest @($QuickPlan.Ctest)
            }
        }
        if ($QuickPlan.Oracle) {
            Invoke-Stage "cpu f64 layer oracle" {
                Invoke-MeasuredCargo (@('test') + $CpuOracleBuild + @('--', '--ignored', '--nocapture'))
            }
        }
        if ($QuickPlan.Runs.Count -gt 0) {
            Invoke-Stage "gpu tests (serialized)" {
                $first = 0
                foreach ($run in $QuickPlan.Runs) {
                    # A narrowed file's env, for its run alone: each key's
                    # value before it is put back after.
                    $saved = @{}
                    foreach ($pair in $run.Env) {
                        $key, $value = $pair -split '=', 2
                        $saved[$key] = [Environment]::GetEnvironmentVariable($key)
                        [Environment]::SetEnvironmentVariable($key, $value)
                    }
                    try {
                        Invoke-MeasuredCargo $run.Arguments
                    } finally {
                        foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key]) }
                    }
                    if ($LASTEXITCODE -ne 0 -and $first -eq 0) { $first = $LASTEXITCODE }
                }
                & $env:ComSpec /d /c "exit $first"
            }
        }
        Write-Host "GPU profile: done. If you stopped the engine that serves your agent, restart it now (runbook step 3, docs/agents/testing.md)."
        exit 0
    }

    if (-not $SkipKernelBuild) {
        # Built above: cmake and ninja find nothing to do, and CTest runs.
        Invoke-Stage "kernel/build.ps1 -Test" {
            & (Join-Path $Repository "kernel/build.ps1") -Test
        }
    }

    if (-not $SkipCargoTests) {
        # The CPU-only oracle, at full parallelism and off the GPU's critical
        # path. IGNIS_GPU_PROFILE is already set, so a missing artifact is a
        # hard failure here too (ADR 0006, docs/agents/testing.md).
        #
        # `--features cuda` matches stage 3's feature set: without it cargo
        # builds the whole dependency tree a second time under a different
        # set, which cost more than this stage's own test does. `--nocapture`
        # for the same reason stage 3 has it.
        Invoke-Stage "cpu f64 layer oracle" {
            Invoke-MeasuredCargo (@('test') + $CpuOracleBuild + @('--', '--ignored', '--nocapture'))
        }

        # `--test-threads=1`: a GPU-gated binary with more than one test (e.g.
        # `openai_http_gpu.rs`) would otherwise run its tests concurrently
        # under libtest's default N-core parallelism -- each independently
        # loading the full artifact onto the single RTX 5090 (ADR 0006),
        # overcommitting the 32 GB card into shared/system GPU memory
        # (GitHub #75; #71 fixed the per-test teardown leak but never wired
        # serialization into this script).
        #
        # `--skip`: the stage above already ran the CPU oracle, and it is the
        # one `#[ignore]`d test in the sweep that touches no GPU.
        #
        # `--nocapture`: libtest swallows a passing test's stdout, which hid
        # every diagnostic this stage exists to produce -- the chunk-
        # decomposition sweep tables (GitHub #92) and the materialize upload
        # figure (GitHub #135) among them. Nothing interleaves at
        # `--test-threads=1`, so there is no reason to capture here.
        # `--exclude ignis-speech`: the speech executor's ignored tests are CPU legs on the study
        # disk, hours long and run alone on the machine (spec speech/01), not GPU tests; the
        # server's speech legs and the Flash-Next artifact's expert hash are skipped by name
        # (`$NotGpuLegs`).
        # `--no-fail-fast`: cargo otherwise stops at the first failing test
        # binary, so one flaky or failing binary hid every GPU test after it
        # (#424, #425); the stage still fails, with every failure listed.
        $Skips = @("--skip", $CpuOracleTest)
        foreach ($Leg in $NotGpuLegs) { $Skips += @("--skip", $Leg) }
        Invoke-Stage "gpu tests (serialized)" {
            Invoke-MeasuredCargo (@('test') + $SweepBuild + @('--no-fail-fast', '--', '--ignored') + $SweepRun + $Skips)
        }
    }

    Write-Host "GPU profile: done. If you stopped the engine that serves your agent, restart it now (runbook step 3, docs/agents/testing.md)."
    exit 0
} finally {
    # In `finally`, so a run that failed a stage still reports where its time
    # went -- that is usually exactly what the reader wants to know.
    Write-StageSummary
    Write-TestSummary
    Remove-Item Env:\IGNIS_GPU_PROFILE -ErrorAction SilentlyContinue
    if ($IncrementalOff) { Remove-Item Env:\CARGO_INCREMENTAL -ErrorAction SilentlyContinue }
    # The marker and the lock are this run's only once it holds the lock: a
    # run that never took it touches neither.
    if ($Hold) {
        Remove-Item $MarkerPath -ErrorAction SilentlyContinue
        Unlock-Gpu $Hold
    }
    Pop-Location
}
