#!/usr/bin/env bash
# GitHub #854 and #860 (README.md): Qwen4-35B-A3B on the simulated 16 GB card's flags, each arm started
# twice in mirrored order. Arms: A the 16 GB budget (offloaded), B the whole card with the step on
# (IGNIS_FN_FIXED_SLOTS=0, nothing to copy), C the whole card as served (no step). Per start: one
# untraced load writing at 1 then 4 requests (3 passes each), and one traced load per count; with
# C_TRACED=first, C is traced in the first start only, as #860 ran it. A start waits while a build
# runs on the host, and a leg a build ran beside is marked VOID.
# Usage, under the GPU lock (make gpu-run CMD='...'), the card otherwise idle:
#   ARTIFACT=<the trellis artifact> EXE_DIR=<dir with ignis-server.exe and ignis-bench.exe> OUT=<dir> \
#     ARMS="A B C" bash tools/expert-residency-step/leg.sh                   # #854
#   ARTIFACT=... EXE_DIR=... OUT=... ARMS="A C" C_TRACED=first bash ...     # #860, once per build
set -u
: "${ARTIFACT:?}" "${EXE_DIR:?}" "${OUT:?}"
ARMS=${ARMS:-A B C}; C_TRACED=${C_TRACED:-every}
HERE=$(cd "$(dirname "$0")" && pwd)
EXE=$(cygpath -m "$EXE_DIR/ignis-server.exe")
BENCH=$(cygpath -m "$EXE_DIR/ignis-bench.exe")
F=(--model-id qwen4-35b-a3b --model-artifact "$ARTIFACT"
   --profile none --model-max-context 131072 --model-kv-format hq-e8-2b --model-prefill-chunk 2048
   --model-prefill-chunk-solo 2048 --spec-decode-lanes 4 --spec-backend off --vision-enabled false
   --ngram-hot-bytes 1G --server-request-timeout 0 --server-stream-timeout 0)
BUDGET=(--vram-budget-bytes 15753940042 --vram-allow-expert-cache-below-floor true)
building() { tasklist //NH 2>/dev/null | grep -qiE "^(cargo|rustc)\.exe"; }
quiet() { # no build on the host: a start beside one is void
  local t0=$(date +%s)
  while building; do
    [ $(( $(date +%s) - t0 )) -gt 1200 ] && { echo "builds still running after 20 min"; exit 3; }
    sleep 10
  done
}
one() { # out trace counts passes env args...
  local out=$1 tr=$2 counts=$3 passes=$4 env=$5; shift 5
  quiet
  echo "== $out ($(date -u +%H:%M:%SZ))"
  EXE=$EXE BENCH=$BENCH OUT=$OUT/$out MODEL=qwen4-35b-a3b AT_ONCE="$counts" TOKENS=512 TRACE=$tr PASSES=$passes \
    EXTRA_ENV="$env" bash "$HERE/trace.sh" "$@" 2>&1 | grep -v "^-rw"
  if building; then echo "!! a build ran beside $out: VOID"; fi
}
for s in 1 2; do
  order=$ARMS; [ $s = 2 ] && order=$(printf '%s\n' $ARMS | tac | tr '\n' ' ')
  for arm in $order; do
    env=""; extra=()
    case $arm in A) extra=("${BUDGET[@]}");; B) env="IGNIS_FN_FIXED_SLOTS=0";; esac
    one $arm-s$s 0 "1 4" 3 "$env" "${F[@]}" "${extra[@]}"
    if [ "$arm" != C ] || [ "$C_TRACED" != first ] || [ $s = 1 ]; then
      for n in 1 4; do one $arm-n$n-s$s-traced 1 "$n" 1 "$env" "${F[@]}" "${extra[@]}"; done
    fi
  done
done
echo "leg done $(date -u +%H:%M:%SZ)"
