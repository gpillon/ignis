#!/usr/bin/env bash
# Single entry point for the explicit GPU test profile on Linux (ADR 0006,
# GitHub #38, #226): the counterpart of scripts/gpu-profile.ps1, with the same
# three stages in the same order, the same flags on each cargo call and the
# same exit codes. Read that script's header for why the entry point
# preflights instead of leaving it to the developer; this one differs only
# where the two hosts do:
#
#   - The preflight is a step below, not a second script: the guard half is
#     mk/linux/gpu.sh (an ignis GPU process anywhere, a standing marker, or
#     more than the threshold resident -- under Linux nvidia-smi reports real
#     VRAM), and on a pass this script writes the marker
#     ignis_core::gpu_profile reads, at ${TMPDIR:-/tmp}/ignis-gpu-preflight.ok
#     (std::env::temp_dir()). It is deleted when the run ends, pass or fail,
#     so one preflight authorizes exactly one run.
#   - The GPU lock is mk/linux/gpulock.py, called with this script's pid; the
#     Windows script dot-sources mk/windows/gpulock.ps1.
#   - Every cargo call passes --target: .cargo/config.toml pins the MSVC
#     triple. TARGET_TRIPLE in the environment overrides the default; the
#     Makefile's hook (mk/os/linux.mk) passes its own.
#   - The kernel stage is kernel/build.sh. The Windows script has no other
#     host-specific step (no WDDM handling, no pdb sweep), so nothing is left
#     out on that account.
#
#   bash scripts/gpu-profile.sh
#   ... --threshold-mib 4096     # the guard's VRAM threshold (default 8192)
#   ... --skip-kernel-build      # skip kernel/build.sh build --test (Rust tests only)
#   ... --skip-cargo-tests       # skip both cargo stages (kernel leaf only)
#   ... --test <name> [--test <name> ...]
#                                # only these #[ignore]d tests, in place of the stages
#   ... --wait-seconds 900       # how long to wait for the GPU lock (default 900)
#   ... --quick [--base main] [--skip a,b] [--dry-run]
#                                # the quick tier, chosen by the diff's areas (#892)
#   ... --minimal [--base main] [--skip a,b] [--dry-run]
#                                # the minimal tier: one representative per touched area
#   ... --run-short              # run even when the machine cannot host the run's tests now (#904)
#   ... --keep-stale             # keep the stale copies of the relinked test executables (#906)
#
# The GPU lock (GitHub #707) is taken next and held for the whole run: while
# another process holds it the script waits up to --wait-seconds, then fails
# naming the holder, before the preflight, so a marker another run owns is
# never touched. The preflight and the marker are then as without the lock.
#
# --test: the single-test mode, for a ticket's own GPU tests. Each name is an
# #[ignore]d test's full name as `cargo test -- --list --ignored` prints it;
# one listing checks that every name resolves (a name that matches nothing
# would otherwise pass with no test run), then each runs alone, as stage 3
# runs, its wall time reported like a stage's.
#
# --quick: the quick tier (#892), as scripts/gpu-profile.ps1 -Quick runs it,
# from the same plan (crates/gpu-plan's `gpu-plan`, read before the lock):
# under the lock, the kernel leaf's build and CTest when the plan names op
# tests, the CPU oracle when it names its binary, and each package's binaries
# serialized, every one run however an earlier one ended. --dry-run prints the
# plan and the commands and leaves before the lock: it touches no GPU.
# --minimal: the minimal tier, run as --quick runs, from `gpu-plan --minimal`'s
# plan (scripts/gpu-profile.ps1 -Minimal).
#
# Stages, each timed and reported at the end (GitHub #135):
#   1. kernel/build.sh build --test    the leaf's own op tests (CTest)
#   2. cpu f64 layer oracle            CPU-only, full libtest parallelism
#   3. gpu tests (serialized)          --ignored, --test-threads=1 (ADR 0006)
#
# The machine paths come first of all (GitHub #894), as in the Windows
# script: each variable mk/gpu-profile-paths.txt lists that the run's tests
# read and the environment lacks is named, and the run ends before it takes
# the lock. `make gpu-profile` exports the ones local.mk sets; a run of this
# script by hand needs them in its environment.
#
# The machine comes last before the lock (#904), as in the Windows script:
# `gpu-plan --environment` prints what the run's test files ask of it beside
# the card (the `needs` lines of mk/gpu-tests.txt) against what it has now,
# and a run a file of which asks more ends there, naming each such file and
# by how much, the lock not taken; --run-short (RUN_SHORT=1 through make)
# prints the same and runs anyway, --dry-run prints the verdict too. A tree
# without mk/gpu-tests.txt (the selftest's stand-in) declares no need.
#
# The stale copies go when the run ends (#906), after the lock: cargo never
# deletes an old artifact, so a relinked test executable's old copy stays in
# deps/. This script builds under the lock and keeps no build report, so
# `gpu-plan --sweep --deps` keeps the newest copy of each unit, as
# `make target-sweep` does (the Windows script keeps the copies its builds
# reported), and the stale units' incremental directories. --keep-stale (KEEP_STALE=1 through make) keeps them; a run whose
# cargo stages never started, or a target with no deps/ (the selftest's
# stand-in), sweeps nothing.
#
# Every cargo call of the run has CARGO_INCREMENTAL=0 unless the caller set
# its own, which wins (#906), as in the Windows script, whose header says why;
# exported to this process and its children alone.
#
# Exit codes: 1 if a machine path the run's tests read is unset, the machine
# cannot host the run's tests (without --run-short), the lock
# stays held past the wait, the preflight refuses
# (its own message says why), or the CPU oracle's name or a --test name no
# longer resolves; 2 for a bad flag; otherwise the exit code
# of the first stage that fails, or 0 if all pass. IGNIS_GPU_PROFILE is only
# ever set inside this process, so nothing outlives the run but the marker
# and the lock, which the EXIT trap removes.

set -uo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
threshold=8192
skip_kernel=0
skip_cargo=0
wait_seconds=900
tests=()
quick=0
minimal=0
base=main
quick_skips=()
dry_run=0
run_short=0
keep_stale=0
usage() {
    echo "usage: gpu-profile.sh [--threshold-mib N] [--skip-kernel-build] [--skip-cargo-tests] [--test NAME ...] [--wait-seconds N] [--quick|--minimal [--base REF] [--skip A,B] [--dry-run]] [--run-short] [--keep-stale]" >&2
    exit 2
}
while [ $# -gt 0 ]; do
    case "$1" in
        --threshold-mib) threshold="${2:?--threshold-mib needs a number}"; shift ;;
        --skip-kernel-build) skip_kernel=1 ;;
        --skip-cargo-tests) skip_cargo=1 ;;
        --test) [ $# -ge 2 ] || usage; tests+=("$2"); shift ;;
        --wait-seconds) [ $# -ge 2 ] || usage; wait_seconds="$2"; shift ;;
        --quick) quick=1 ;;
        --minimal) minimal=1 ;;
        --base) [ $# -ge 2 ] || usage; base="$2"; shift ;;
        --skip) [ $# -ge 2 ] || usage; quick_skips+=("$2"); shift ;;
        --dry-run) dry_run=1 ;;
        --run-short) run_short=1 ;;
        --keep-stale) keep_stale=1 ;;
        *) usage ;;
    esac
    shift
done
# --quick and --minimal are two tiers, run alike from their own plans; either
# and --test are two modes; --skip and --dry-run belong to a tier.
if [ "$quick" = 1 ] && [ "$minimal" = 1 ]; then usage; fi
tier=quick
if [ "$minimal" = 1 ]; then quick=1; tier=minimal; fi
if [ "$quick" = 1 ] && [ "${#tests[@]}" -gt 0 ]; then usage; fi
if [ "$quick" = 0 ] && { [ "$dry_run" = 1 ] || [ "${#quick_skips[@]}" -gt 0 ]; }; then usage; fi

cargo="${CARGO:-cargo}"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
target="${TARGET_TRIPLE:-x86_64-unknown-linux-gnu}"
marker="${TMPDIR:-/tmp}/ignis-gpu-preflight.ok"
lockctl() { "${PYTHON:-python3}" "$repo/mk/linux/gpulock.py" "$@"; }

# What the run's test files ask of the machine against what it has now
# (#904), printed; gpu-plan's exit code, 3 where a file asks more than it has.
# Its arguments: the tier's plan's, --files a,b or --all.
check_environment() {
    [ -f "$repo/mk/gpu-tests.txt" ] || return 0
    (cd "$repo" && "$cargo" run --quiet -p ignis-gpu-plan --target "$target" --bin gpu-plan -- --environment "$@")
}

# The CPU-only f64 layer oracle (GitHub #56): it runs as its own stage at
# libtest's default parallelism, and the serialized sweep skips it by name
# (GitHub #135).
cpu_oracle_test="gqa_and_gdn_references_cover_two_tokens"

# The `--ignored` tests that touch no GPU, which the sweep skips by name too:
# ignis-server's speech legs on the CPU and ignis-artifact's hash of the
# Flash-Next artifact's expert bytes, which runs after each conversion or pack
# of it instead (GitHub #901). The same list is in scripts/gpu-profile.ps1:
# each binary has a test that its leg's name is listed there, so keep the two
# equal.
not_gpu_legs=(
    the_eleven_dictations_through_the_real_route_at_real_time_pace
    the_smallest_speech_entry_downloads_and_verifies_against_its_pins
    the_diarizer_adapter_steps_the_crates_stream_on_its_own_pool
    the_diarizer_keeps_up_with_a_conversation_at_real_time_pace
    every_item_of_the_conversations_sends_its_text_whole_at_its_end
    a_long_monologue_keeps_its_live_text_with_speakers_on
    real_flash_next_expert_bytes_are_the_converters
    the_nvfp4_files_dflash2_drafter_opens_from_the_file
)

# Stage 3's cargo flags, which --test shares (each is explained at stage 3
# below): the build's, which --test's listing takes too so that nothing is
# built twice, and the run's.
sweep_build=(--workspace --exclude ignis-speech --features cuda --target "$target")
sweep_run=(--test-threads=1 --nocapture)

stage_names=()
stage_secs=()

now() { date +%s.%N; }

write_summary() {
    [ "${#stage_names[@]}" -gt 0 ] || return 0
    local i total=0
    echo
    echo "GPU profile: stage wall time"
    for i in "${!stage_names[@]}"; do
        printf '  %9.1fs  %s\n' "${stage_secs[$i]}" "${stage_names[$i]}"
        total="$(awk -v a="$total" -v b="${stage_secs[$i]}" 'BEGIN { print a + b }')"
    done
    printf '  %9.1fs  total\n' "$total"
}

# The stale copies of the run's test executables (#906), once the lock is
# freed: of each unit, all but the newest copy, with their own files.
stages_ran=0
sweep_stale() {
    [ "$stages_ran" = 1 ] && [ "$skip_cargo" = 0 ] && [ "$keep_stale" = 0 ] || return 0
    local dir="${CARGO_TARGET_DIR:-target}"
    case "$dir" in /*) ;; *) dir="$repo/$dir" ;; esac
    [ -d "$dir/$target/debug/deps" ] || return 0
    (cd "$repo" && "$cargo" run --quiet -p ignis-gpu-plan --target "$target" --bin gpu-plan -- --sweep --deps "$dir/$target/debug/deps") ||
        echo "GPU profile: the sweep of the stale copies failed: the target keeps them."
}

# In an EXIT trap, so a run that failed a stage still reports where its time
# went, and neither the marker nor the lock outlives the run.
finish() {
    local code=$?
    trap - EXIT
    write_summary
    unset IGNIS_GPU_PROFILE
    rm -f "$marker"
    lockctl release --pid $$
    sweep_stale
    exit "$code"
}

# A GPU-gated step that failed: report it and leave with its own exit code.
fail_with_code() { # <what> <code>
    echo "GPU profile: $1 failed (exit $2)." >&2
    exit "$2"
}

# Run one stage, record its wall time, fail the run with the stage's own code.
invoke_stage() { # <name> <command ...>
    local name="$1" began code ended secs
    shift
    echo "GPU profile: $name"
    began="$(now)"
    "$@"
    code=$?
    ended="$(now)"
    secs="$(awk -v a="$began" -v b="$ended" 'BEGIN { print b - a }')"
    stage_names+=("$name")
    stage_secs+=("$secs")
    printf 'GPU profile: %s -- %.1fs\n' "$name" "$secs"
    if [ "$code" -ne 0 ]; then fail_with_code "$name" "$code"; fi
}

skips=(--skip "$cpu_oracle_test")
for leg in "${not_gpu_legs[@]}"; do skips+=(--skip "$leg"); done

# --quick's plan, before the lock: it needs no card. Read into CTest's
# arguments (none when the plan runs no op test), whether the CPU oracle runs,
# and one run's flags per package, plain names split on spaces, then one per
# narrowed file, its env (K=V pairs, for that run alone) in quick_envs.
quick_ctest=()
quick_oracle=0
quick_runs=()
quick_envs=()
if [ "$quick" = 1 ]; then
    plan_args=(--base "$base")
    if [ "$minimal" = 1 ]; then plan_args=(--minimal "${plan_args[@]}"); fi
    for name in ${quick_skips[@]+"${quick_skips[@]}"}; do plan_args+=(--skip "$name"); done
    plan="$(cd "$repo" && "$cargo" run --quiet -p ignis-gpu-plan --target "$target" --bin gpu-plan -- "${plan_args[@]}")"
    code=$?
    if [ "$code" -ne 0 ]; then fail_with_code "the $tier tier's plan (gpu-plan)" "$code"; fi
    printf '%s\n' "$plan"
    while read -r word rest; do
        case "$word" in
            ctest)
                if [ "$rest" != none ] && [ "$skip_kernel" = 0 ]; then
                    quick_ctest=(--test-dir "$repo/kernel/build" --output-on-failure)
                    if [ "$rest" != all ]; then quick_ctest+=(-R "$rest"); fi
                fi ;;
            run)
                [ "$skip_cargo" = 0 ] || continue
                read -r -a words <<< "$rest"
                flags="-p ${words[0]} --features cuda --target $target"
                binaries=0
                for binary in "${words[@]:1}"; do
                    # The CPU oracle runs as its own stage, at full parallelism.
                    if [ "$binary" = layer_reference_real ]; then quick_oracle=1; else flags+=" --test $binary"; binaries=1; fi
                done
                if [ "$binaries" = 1 ]; then quick_runs+=("$flags"); quick_envs+=(""); fi ;;
            narrow)
                [ "$skip_cargo" = 0 ] || continue
                read -r package binary pairs <<< "$rest"
                quick_runs+=("-p $package --features cuda --target $target --test $binary")
                quick_envs+=("$pairs") ;;
            \#*|'') ;;
            *) fail_with_code "the $tier tier's plan (a line it does not know: $word $rest)" 2 ;;
        esac
    done <<< "$plan"
    if [ "$dry_run" = 1 ]; then
        echo "GPU profile: dry run -- under the lock, after the preflight:"
        if [ "${#quick_ctest[@]}" -gt 0 ]; then
            echo "  bash kernel/build.sh build"
            echo "  ctest ${quick_ctest[*]}"
        fi
        if [ "$quick_oracle" = 1 ]; then echo "  $cargo test -p ignis-artifact --features cuda --target $target --test layer_reference_real -- --ignored --nocapture"; fi
        for i in ${quick_runs[@]+"${!quick_runs[@]}"}; do echo "  ${quick_envs[$i]:+${quick_envs[$i]} }$cargo test ${quick_runs[$i]} --no-fail-fast -- --ignored ${sweep_run[*]} ${skips[*]}"; done
        if [ "$skip_cargo" = 0 ]; then
            check_environment "${plan_args[@]}"
            code=$?
            if [ "$code" = 3 ]; then echo "GPU profile: dry run -- the machine cannot host the run's tests now (above): the run would end here, before the lock, without --run-short (RUN_SHORT=1)."
            elif [ "$code" -ne 0 ]; then fail_with_code "the machine's check (gpu-plan --environment)" "$code"; fi
        fi
        echo "GPU profile: dry run -- nothing built, the GPU lock and the card untouched."
        exit 0
    fi
fi

# Each package's binaries of --quick's plan, serialized as stage 3 runs them:
# every one runs however an earlier one ended, and the first failure's code
# is the stage's.
quick_sweep() {
    local first=0 i code
    for i in "${!quick_runs[@]}"; do
        # shellcheck disable=SC2086 # plain names and K=V pairs, split on purpose
        env ${quick_envs[$i]} "$cargo" test ${quick_runs[$i]} --no-fail-fast -- --ignored "${sweep_run[@]}" "${skips[@]}"
        code=$?
        if [ "$code" -ne 0 ] && [ "$first" -eq 0 ]; then first=$code; fi
    done
    return "$first"
}


# The machine paths the run's tests read, before the lock (GitHub #894): of
# the ones mk/gpu-profile-paths.txt lists, those the run's files name -- a
# --test run's, the sources that define each name (every one listed where a
# name is found in none), the stages' trees where one is skipped, else every
# one listed -- each unset here is named and the run ends: a test that finds
# no file at its path fails under the profile.
run_files=()
whole_list=1
if [ "${#tests[@]}" -gt 0 ]; then
    whole_list=0
    for name in "${tests[@]}"; do
        pattern="\\bfn +${name##*::} *[<(]"
        found="$( { grep -lE -- "$pattern" "$repo"/crates/*/tests/*.rs; grep -rlE --include='*.rs' -- "$pattern" "$repo"/crates/*/src; } 2>/dev/null | grep -v '/crates/speech/')"
        if [ -z "$found" ]; then whole_list=1; break; fi
        while IFS= read -r file; do run_files+=("$file"); done <<< "$found"
    done
elif [ "$skip_kernel" = 1 ] || [ "$skip_cargo" = 1 ]; then
    whole_list=0
    if [ "$skip_kernel" = 0 ]; then
        while IFS= read -r file; do run_files+=("$file"); done < <(find "$repo/kernel/tests" -type f -not -path '*/fixtures/*' 2>/dev/null)
    fi
    if [ "$skip_cargo" = 0 ]; then
        while IFS= read -r file; do run_files+=("$file"); done < <(find "$repo/crates" -name '*.rs' -not -path '*/crates/speech/*' 2>/dev/null)
    fi
fi
missing=()
while IFS= read -r line; do
    name="${line%%#*}"
    name="${name//[[:space:]]/}"
    [ -n "$name" ] || continue
    if [ "$whole_list" = 0 ]; then
        [ "${#run_files[@]}" -gt 0 ] && grep -qw -- "$name" "${run_files[@]}" || continue
    fi
    [ -n "${!name:-}" ] || missing+=("$name")
done < "$repo/mk/gpu-profile-paths.txt"
if [ "${#missing[@]}" -gt 0 ]; then
    printf -v unset_names '%s, ' "${missing[@]}"
    echo "GPU profile: the run's tests read ${unset_names%, }, unset here. Set each in local.mk (local.mk.example says what it names) and run the profile through make (make gpu-profile), which exports them -- the GPU lock not taken." >&2
    exit 1
fi

# The machine, last before the lock (#904): the run's files' needs against
# what it has now -- the tier's plan's, a --test run's files (every one listed
# where a name is found in none), else the manifest's every one. A run with
# no cargo stage has none.
if [ "$skip_cargo" = 0 ]; then
    if [ "$quick" = 1 ]; then
        environment=("${plan_args[@]}")
    elif [ "${#tests[@]}" -gt 0 ] && [ "$whole_list" = 0 ]; then
        printf -v joined '%s,' ${run_files[@]+"${run_files[@]}"}
        environment=(--files "${joined%,}")
    else
        environment=(--all)
    fi
    check_environment "${environment[@]}"
    code=$?
    if [ "$code" = 3 ] && [ "$run_short" = 1 ]; then
        echo "GPU profile: --run-short: running although the machine cannot host the run's tests now (above): the files named there will fail."
    elif [ "$code" = 3 ]; then
        echo "GPU profile: the machine cannot host the run's tests now (above): free what they ask, or run anyway with RUN_SHORT=1 (--run-short) -- the GPU lock not taken." >&2
        exit 1
    elif [ "$code" -ne 0 ]; then
        fail_with_code "the machine's check (gpu-plan --environment)" "$code"
    fi
fi

# The lock, before the preflight: a wait that runs out leaves before the
# preflight. Held from here to the EXIT trap.
what="gpu-profile${tests[*]:+ --test ${tests[*]}}"
if [ "$quick" = 1 ]; then what="gpu-profile --$tier --base $base"; fi
if ! lockctl acquire --pid $$ --wait "$wait_seconds" --command "$what"; then
    echo "GPU profile: the GPU lock is held (see above) -- not running the GPU profile." >&2
    exit 1
fi
trap finish EXIT

# The preflight: any earlier pass is cleared first, so a refusal never leaves
# an older one standing; the guard refuses a held card (the lock this run
# holds aside); a pass is recorded.
rm -f "$marker"
if ! bash "$repo/mk/linux/gpu.sh" guard "$threshold" $$; then
    echo "GPU profile: preflight refused (see above) -- not running the GPU profile." >&2
    exit 1
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$marker"

cd "$repo" || exit 1
export IGNIS_GPU_PROFILE=1
stages_ran=1
echo "GPU profile: preflight passed -- running the profile."

if [ "${#tests[@]}" -gt 0 ]; then
    # The sweep's build and flags, narrowed to the named tests: one listing
    # that each name resolves, then each test alone.
    listed="$("$cargo" test "${sweep_build[@]}" -- --list --ignored --exact "${tests[@]}")"
    code=$?
    if [ "$code" -ne 0 ]; then fail_with_code "listing the named tests" "$code"; fi
    for name in "${tests[@]}"; do
        if ! grep -qxF -- "$name: test" <<< "$listed"; then
            echo "GPU profile: no #[ignore]d test is named '$name' (cargo test -- --list --ignored --exact): not running the named tests." >&2
            exit 1
        fi
    done
    for name in "${tests[@]}"; do
        invoke_stage "gpu test $name" \
            "$cargo" test "${sweep_build[@]}" --no-fail-fast -- --ignored --exact "${sweep_run[@]}" "$name"
    done
    echo "GPU profile: done. If you stopped the engine that serves your agent, restart it now (runbook step 3, docs/agents/testing.md)."
    exit 0
fi

if [ "$quick" = 1 ]; then
    if [ "${#quick_ctest[@]}" -gt 0 ]; then
        invoke_stage "kernel/build.sh build" bash kernel/build.sh build
        invoke_stage "ctest (the $tier tier's op tests)" ctest "${quick_ctest[@]}"
    fi
    if [ "$quick_oracle" = 1 ]; then
        invoke_stage "cpu f64 layer oracle" \
            "$cargo" test -p ignis-artifact --features cuda --target "$target" --test layer_reference_real -- --ignored --nocapture
    fi
    if [ "${#quick_runs[@]}" -gt 0 ]; then
        invoke_stage "gpu tests (serialized)" quick_sweep
    fi
    echo "GPU profile: done. If you stopped the engine that serves your agent, restart it now (runbook step 3, docs/agents/testing.md)."
    exit 0
fi

if [ "$skip_kernel" = 0 ]; then
    invoke_stage "kernel/build.sh build --test" bash kernel/build.sh build --test
fi

if [ "$skip_cargo" = 0 ]; then
    # Stage 3 excludes the CPU oracle by test-name string; check the name still
    # resolves before relying on it (a rename would silently put the oracle
    # back inside the serialization).
    listed="$("$cargo" test -p ignis-artifact --features cuda --target "$target" --test layer_reference_real -- --list)"
    code=$?
    if [ "$code" -ne 0 ]; then fail_with_code "listing the CPU oracle's tests" "$code"; fi
    if ! grep -qF -- "$cpu_oracle_test" <<< "$listed"; then
        echo "GPU profile: '$cpu_oracle_test' is no longer a test in layer_reference_real, so stage 3's --skip would stop matching and re-run the CPU oracle inside the serialized sweep. Update cpu_oracle_test in this script." >&2
        exit 1
    fi

    # The CPU-only oracle, at full parallelism. `--features cuda` matches stage
    # 3's feature set (else cargo builds the dependency tree twice).
    invoke_stage "cpu f64 layer oracle" \
        "$cargo" test -p ignis-artifact --features cuda --target "$target" --test layer_reference_real -- --ignored --nocapture

    # --test-threads=1: one GPU-gated binary's tests must not load the artifact
    # concurrently onto the one card (ADR 0006, GitHub #75). --skip: the CPU
    # oracle ran above, and the not-GPU legs (not_gpu_legs) are not GPU tests.
    # --nocapture: the sweep's diagnostics are its point. --exclude
    # ignis-speech: its ignored tests are CPU legs on the study disk (spec
    # speech/01). --no-fail-fast: one failing binary must not hide every GPU
    # test after it (#424, #425); the stage still fails, with every failure
    # listed.
    invoke_stage "gpu tests (serialized)" \
        "$cargo" test "${sweep_build[@]}" --no-fail-fast -- --ignored "${sweep_run[@]}" "${skips[@]}"
fi

echo "GPU profile: done. If you stopped the engine that serves your agent, restart it now (runbook step 3, docs/agents/testing.md)."
exit 0
