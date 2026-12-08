#!/usr/bin/env bash
# The behavioural test of mk/test-machine-local.sh (`make
# test-machine-local-selftest`, GitHub #709). Each case is a list in a temp
# directory and the script's `--plan`, or a stand-in cargo that only records
# how it was run, so it builds nothing and runs no test. The one real file it
# reads is mk/machine-local-tests.txt, whose every listed target the plan must
# run. The release workflow's test job runs it on both hosts.

set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
script="$here/test-machine-local.sh"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
failed=0

fail() {
    echo "FAIL: $1" >&2
    failed=1
}

# A list as one is written: comments, a blank line, an exemption, a CRLF line
# from a Windows checkout, an indented path; targets of their own, and
# modules of two crates' CPU suites (#895), one of them a CRLF line.
printf '%s\n' '# a comment' '' 'crates/a/tests/first.rs' 'exempt crates/b/tests/exempt.rs: a reason' >"$dir/list"
printf '%s\n' 'crates/d/tests/d_cpu/fourth.rs' 'exempt crates/d/tests/d_cpu/exempt.rs: a reason' >>"$dir/list"
printf 'crates/c/tests/second.rs\r\n' >>"$dir/list"
printf 'crates/e/tests/e_cpu/sixth.rs\r\n' >>"$dir/list"
printf '  crates/c/tests/third.rs\n' >>"$dir/list"
printf '  crates/d/tests/d_cpu/fifth.rs\n' >>"$dir/list"
plan=$(IGNIS_MACHINE_LOCAL_LIST="$dir/list" CARGO=cargo bash "$script" --plan --target x86_64-unknown-linux-gnu)
want="cargo test --workspace --no-fail-fast --target x86_64-unknown-linux-gnu --test first --test second --test third -- --show-output
cargo test --workspace --no-fail-fast --target x86_64-unknown-linux-gnu --test d_cpu --test e_cpu -- --show-output fourth:: sixth:: fifth::"
[ "$plan" = "$want" ] || fail "the plan of a written list is
  $plan
not
  $want"

# The real list: every listed target of its own, and no exempt one, is a
# --test; every listed suite module is its suite's --test and its name's
# filter.
real="$here/machine-local-tests.txt"
paths=$(sed 's/\r$//' "$real" | grep -E '^[[:space:]]*crates/' | sed 's/^[[:space:]]*//')
listed=$( (printf '%s\n' "$paths" | grep -vE '^crates/[^/]+/tests/[^/]+/' | sed 's#.*/##; s/\.rs$//'
           printf '%s\n' "$paths" | grep -E '^crates/[^/]+/tests/[^/]+/' | sed 's#/[^/]*$##; s#.*/##') | sort -u)
filtered=$(printf '%s\n' "$paths" | grep -E '^crates/[^/]+/tests/[^/]+/' | sed 's#.*/##; s/\.rs$/::/' | sort)
realplan=$(CARGO=cargo bash "$script" --plan)
planned=$(printf '%s\n' "$realplan" | tr ' ' '\n' | grep -A1 -x -- --test | grep -vx -- --test | grep -vx -- -- | sort -u)
planfilters=$(printf '%s\n' "$realplan" | sed -n 's/.* -- --show-output\(.*\)/\1/p' | tr ' ' '\n' | grep -v '^$' | sort)
[ -n "$listed" ] || fail "the real list lists no target"
[ "$listed" = "$planned" ] || fail "the plan of the real list runs $(echo $planned), the list names $(echo $listed)"
[ "$filtered" = "$planfilters" ] || fail "the plan of the real list filters $(echo $planfilters), the list names $(echo $filtered)"
for exempt in $(sed 's/\r$//' "$real" | grep -E '^exempt ' | sed 's/^exempt //; s/:.*//; s#.*/##; s/\.rs$//'); do
    printf '%s\n' "$planned" | grep -qx -- "$exempt" && fail "the plan runs the exempt target $exempt"
    printf '%s\n' "$planfilters" | grep -qx -- "$exempt::" && fail "the plan runs the exempt module $exempt"
done

# A line that is not a target's path is refused, and so is a list of none.
printf '%s\n' 'crates/a/tests/first' >"$dir/bad"
IGNIS_MACHINE_LOCAL_LIST="$dir/bad" bash "$script" --plan >/dev/null 2>&1
[ $? = 2 ] || fail "a line that is not a .rs path is not refused"
printf '%s\n' '# only a comment' >"$dir/none"
IGNIS_MACHINE_LOCAL_LIST="$dir/none" bash "$script" --plan >/dev/null 2>&1
[ $? = 2 ] || fail "a list of no target is not refused"

# The run: a stand-in cargo records its arguments and IGNIS_TEST_CUDA, prints
# a skip as a test would, and exits with $STUB_EXIT (its first run) and
# $STUB_EXIT_2 (its second).
cat >"$dir/cargo" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$STUB_DIR/args"
printf '%s\n' "${IGNIS_TEST_CUDA-unset}" >"$STUB_DIR/cuda"
echo "running 1 test"
echo "skip: D:/models/model.ninfer does not exist"
[ "$(wc -l <"$STUB_DIR/args")" = 1 ] || exit "$STUB_EXIT_2"
exit "$STUB_EXIT"
EOF
chmod +x "$dir/cargo"
run() {
    rm -f "$dir/args"
    STUB_DIR="$dir" STUB_EXIT=$1 STUB_EXIT_2=${2:-0} IGNIS_TEST_CUDA=1 CARGO="$dir/cargo" IGNIS_MACHINE_LOCAL_LIST="$dir/list" \
        bash "$script" --target x86_64-unknown-linux-gnu >"$dir/out" 2>&1
}
run 0 || fail "a green cargo test fails the run: $(cat "$dir/out")"
[ "$(cat "$dir/args")" = "$(printf '%s\n' "$want" | sed 's/^cargo //')" ] || fail "cargo ran as $(cat "$dir/args"), the plan says $want"
[ "$(cat "$dir/cuda")" = unset ] || fail "IGNIS_TEST_CUDA reached the tests: $(cat "$dir/cuda")"
grep -q '^  skip: D:/models/model.ninfer does not exist$' "$dir/out" || fail "the skip is not gathered at the end: $(cat "$dir/out")"
run 101
[ $? = 101 ] || fail "a red cargo test does not fail the run with its status"
[ "$(wc -l <"$dir/args")" = 2 ] || fail "a red first command stops the run before the suites' command"
run 0 101
[ $? = 101 ] || fail "a red suites' command does not fail the run with its status"

if [ "$failed" = 0 ]; then
    echo "test-machine-local-selftest: ok"
fi
exit "$failed"
