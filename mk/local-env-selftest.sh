#!/usr/bin/env bash
# The behavioural test of make's machine-local environment (`make
# local-env-selftest`, GitHub #893): the clone's shared local.mk, read from any
# of its worktrees, below a worktree's own local.mk, the environment and the
# command line; the machine paths a recipe is given; a start, or the kernel
# build, refused at once when the path it needs is not set; and on Windows a
# session that runs the kernel build gets its environment back. It copies the
# make files into a throwaway repository with a real `git worktree add`,
# and writes only under a temporary directory it removes. No cargo, no GPU.

set -uo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

failed=0
fail() { printf '  FAIL: %s\n' "$*" >&2; failed=$((failed + 1)); }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export GIT_AUTHOR_NAME=selftest GIT_AUTHOR_EMAIL=selftest@example.invalid
export GIT_COMMITTER_NAME=selftest GIT_COMMITTER_EMAIL=selftest@example.invalid
# The make files alone, committed, then a worktree of them.
main="$tmp/main"
mkdir -p "$main/mk"
cp "$repo/Makefile" "$repo/local.mk.example" "$main/"
cp "$repo/mk/config.mk" "$main/mk/"
cp -R "$repo/mk/os" "$main/mk/"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) windows=1 ;; *) windows= ;; esac
# A recipe that prints the machine paths it was given, from a makefile read
# after the Makefile.
printf 'probe:\n\t@env | grep "^IGNIS_" | sort\n' > "$tmp/probe.mk"
probe() { make -s -C "$1" --no-print-directory -f Makefile -f "$tmp/probe.mk" probe 2>/dev/null; }

# The machine paths, as the make files list them; they come from the files
# below, never from the shell that runs the selftest.
machine_paths="$(make -s -C "$main" --no-print-directory print-MACHINE_PATHS 2>/dev/null | sed -n 's/^MACHINE_PATHS=//p')"
[ -n "$machine_paths" ] || fail "make print-MACHINE_PATHS names no variable"
for var in $machine_paths; do
    unset "$var"
    grep -q "^# $var ?= " "$repo/local.mk.example" || fail "local.mk.example lists no '# $var ?= <placeholder>'"
done
git -c core.fsmonitor=false -C "$main" init -q .
git -c core.fsmonitor=false -C "$main" add -A .
git -c core.fsmonitor=false -C "$main" commit -q -m "the make files"
wt="$tmp/wt"
git -c core.fsmonitor=false -C "$main" worktree add -q "$wt" 2>/dev/null || fail "git worktree add"

# `make print-<VAR>` in tree $1, the rest of the arguments passed to make.
value() { local tree="$1" var="$2"; shift 2; make -s -C "$tree" --no-print-directory "print-$var" "$@" 2>/dev/null | sed -n "s/^$var=//p"; }
is() { # <label> <got> <want>
    [ "$2" = "$3" ] || fail "$1: '$2', not '$3'"
}

# --- the shared local.mk, read from a worktree with none of its own ------
printf 'IGNIS_QWEN4_DIR ?= shared-qwen4\n' > "$main/local.mk"
is "a worktree reads the shared local.mk" "$(value "$wt" IGNIS_QWEN4_DIR)" shared-qwen4
is "the main checkout reads its own" "$(value "$main" IGNIS_QWEN4_DIR)" shared-qwen4

# --- precedence: the worktree's own, the environment, the command line ----
printf 'IGNIS_QWEN4_DIR ?= own-qwen4\n' > "$wt/local.mk"
is "the worktree's own local.mk wins over the shared one" "$(value "$wt" IGNIS_QWEN4_DIR)" own-qwen4
is "the environment wins over both" "$(IGNIS_QWEN4_DIR=env-qwen4 value "$wt" IGNIS_QWEN4_DIR)" env-qwen4
is "the command line wins over the environment" \
    "$(IGNIS_QWEN4_DIR=env-qwen4 value "$wt" IGNIS_QWEN4_DIR IGNIS_QWEN4_DIR=cli-qwen4)" cli-qwen4
# A knob only the shared file sets still reaches a worktree with its own.
printf 'IGNIS_FLASH_NEXT_DIR ?= shared-fn\n' >> "$main/local.mk"
is "a knob the worktree's file leaves unset" "$(value "$wt" IGNIS_FLASH_NEXT_DIR)" shared-fn
rm -f "$wt/local.mk"

# --- the machine paths reach every recipe, and only once set ---------------
got="$(probe "$wt")"
case "$got" in *"IGNIS_QWEN4_DIR=shared-qwen4"*) ;; *) fail "a recipe is not given IGNIS_QWEN4_DIR: $got" ;; esac
case "$got" in *"IGNIS_FLASH_NEXT_DIR=shared-fn"*) ;; *) fail "a recipe is not given IGNIS_FLASH_NEXT_DIR: $got" ;; esac
rm -f "$main/local.mk"
# An empty variable would hand a test Some(""), which skips its own fallback.
got="$(probe "$wt")"
for var in $machine_paths; do
    case "$got" in *"$var="*) fail "no local.mk, yet a recipe is given $var: $got" ;; esac
    is "no local.mk: $var has no default" "$(value "$wt" "$var")" ""
done

# --- a model whose artifact is a path nobody set ---------------------------
# make config still prints; a start fails at once, before its build or its
# freshness check, naming the variable and local.mk.example.
make -s -C "$wt" --no-print-directory config CUDA=1 MODEL=flash-next >/dev/null 2>&1 || fail "make config MODEL=flash-next fails with no path set"
refused() { # <label> <variable> <make arguments...>
    local label="$1" var="$2" out code
    shift 2
    out="$(make -C "$wt" --no-print-directory "$@" 2>&1)"; code=$?
    [ "$code" -ne 0 ] || fail "$label: exit 0"
    case "$out" in *"$var"*"local.mk.example"*) ;; *) fail "$label: names neither $var nor local.mk.example: $out" ;; esac
    case "$out" in *"not built"*|*"out of date"*) fail "$label: not refused at once: $out" ;; esac
}
refused "make start MODEL=flash-next" IGNIS_FLASH_NEXT_DIR start CUDA=1 MODEL=flash-next
refused "make dev MODEL=image" IGNIS_IMAGE_ARTIFACT dev CUDA=1 MODEL=image
refused "make run MODEL=qwen4-35b-a3b" ARTIFACT run CUDA=1 MODEL=qwen4-35b-a3b
# Set in the shared local.mk, the model's artifact follows it.
printf 'IGNIS_FLASH_NEXT_DIR ?= shared-fn\nIGNIS_IMAGE_ARTIFACT ?= shared-image.ninfer\n' > "$main/local.mk"
is "MODEL=flash-next's artifact" "$(value "$wt" ARTIFACT MODEL=flash-next)" shared-fn/qwen3_8_flash_next_trellis_a25-v2.ninfer
is "MODEL=image's artifact" "$(value "$wt" ARTIFACT MODEL=image)" shared-image.ninfer
is "ARTIFACT named wins" "$(value "$wt" ARTIFACT MODEL=flash-next ARTIFACT=named.ninfer)" named.ninfer
rm -f "$main/local.mk"

# --- a tree outside any git repository: no shared file, and no complaint ---
plain="$tmp/plain"
mkdir -p "$plain/mk"
cp "$main/Makefile" "$plain/"
cp -R "$main/mk/." "$plain/mk/"
out="$(GIT_CEILING_DIRECTORIES="$tmp" make -s -C "$plain" --no-print-directory print-IGNIS_QWEN4_DIR 2>&1)"
is "outside a repository" "$out" "IGNIS_QWEN4_DIR="

# --- Windows: the kernel build with no ninja on PATH and none named ---------
# A copy of kernel/build.ps1 with no CMakeLists.txt beside it, run on a PATH of
# System32 alone, so nothing past its ninja check could build.
if [ -n "$windows" ]; then
    mkdir -p "$tmp/kernel"
    cp "$repo/kernel/build.ps1" "$tmp/kernel/"
    out="$(env -u IGNIS_NINJA_DIR PATH="/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0" \
        powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$tmp/kernel/build.ps1")" 2>&1)"
    code=$?
    [ "$code" -ne 0 ] || fail "kernel build with no ninja: exit 0"
    case "$out" in *IGNIS_NINJA_DIR*local.mk.example*) ;; *) fail "kernel build with no ninja names neither IGNIS_NINJA_DIR nor local.mk.example: $out" ;; esac
fi

# --- Windows: the kernel build leaves its caller's environment as it was ----
# The GPU profile runs kernel/build.ps1 in its own session, then cargo: the
# MSVC environment the build imports (no cl.exe on this PATH, so it does, when
# Visual Studio is installed) and the ninja directory it puts on PATH must not
# reach that cargo (VCINSTALLDIR and VSCMD_ARG_TGT_ARCH are in the C
# dependencies' fingerprints). Stand-ins for cmake (a function, which comes
# before any cmake the import puts on PATH), ninja and nvcc let the copy run
# to its end; a CUDA_PATH with no nvcc makes it fail half way.
if [ -n "$windows" ]; then
    mkdir -p "$tmp/ninja" "$tmp/cuda/bin" "$tmp/nocuda"
    : > "$tmp/ninja/ninja.exe"
    : > "$tmp/cuda/bin/nvcc.exe"
    cat > "$tmp/caller.ps1" <<'EOF'
function cmake { $global:LASTEXITCODE = 0 }
function Get-EnvLines { [Environment]::GetEnvironmentVariables().GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" } }
$before = Get-EnvLines
try { & $args[0] $args[1]; $code = $LASTEXITCODE } catch { $code = 'error' }
Compare-Object $before (Get-EnvLines) | ForEach-Object { "changed: $($_.InputObject)" }
"code=$code"
EOF
    # in_session <name> <CUDA_PATH> <expected code>
    in_session() {
        out="$(env -u VCINSTALLDIR -u VSCMD_ARG_TGT_ARCH \
            PATH="/c/Windows/System32:/c/Windows/System32/WindowsPowerShell/v1.0" \
            IGNIS_NINJA_DIR="$(cygpath -w "$tmp/ninja")" CUDA_PATH="$(cygpath -w "$2")" \
            powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$tmp/caller.ps1")" \
            "$(cygpath -w "$tmp/kernel/build.ps1")" "$(cygpath -w "$tmp/kernel-build")" 2>&1)"
        case "$out" in *"code=$3"*) ;; *) fail "kernel build in a session, $1: no 'code=$3' in: $out" ;; esac
        changed="$(grep '^changed: ' <<< "$out" | head -n 5 | cut -c1-160)"
        [ -z "$changed" ] || fail "kernel build in a session, $1: the caller's environment changed: $changed"
        vswhere="$(cygpath -u "$(printenv 'ProgramFiles(x86)')")/Microsoft Visual Studio/Installer/vswhere.exe"
        if [ -e "$vswhere" ]; then
            case "$out" in *"imported MSVC env"*) ;; *) fail "kernel build in a session, $1: no MSVC import to undo: $out" ;; esac
        fi
    }
    in_session "to its end" "$tmp/cuda" 0
    in_session "failing half way" "$tmp/nocuda" error
fi

if [ "$failed" -ne 0 ]; then
    printf 'local-env-selftest: %d failure(s)\n' "$failed" >&2
    exit 1
fi
echo "local-env-selftest: ok"
