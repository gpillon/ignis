#!/usr/bin/env bash
# GitHub #854 and #860 (README.md): one server start (optionally under Nsight Systems), a warm-up, then
# AT_ONCE requests at once writing TOKENS each, the metrics read before and after; the
# server stopped; the CUDA trace exported to CSV and the capture deleted. With BENCH (an
# ignis-bench executable) a traced start is also split by `ignis-bench step-parts` into
# step-parts.md. NSYS names the profiler's executable where `nsys` is not on PATH.
# Usage: EXE=... OUT=... MODEL=... AT_ONCE=1 TOKENS=512 TRACE=1 PORT=18854 MPORT=19854 \
#        EXTRA_ENV="IGNIS_FN_FIXED_SLOTS=0" bash trace.sh <server args after the driver's own>
set -u
: "${EXE:?}" "${OUT:?}" "${MODEL:?}"
AT_ONCE=${AT_ONCE:-1}; TOKENS=${TOKENS:-512}; TRACE=${TRACE:-1}; PORT=${PORT:-18854}; MPORT=${MPORT:-19854}
PASSES=${PASSES:-1}; EXTRA_ENV=${EXTRA_ENV:-}
NSYS=${NSYS:-nsys}
HERE=$(cd "$(dirname "$0")" && pwd)
FIX=$(cd "$HERE/../../crates/bench/fixtures/small_card" && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
: > "$OUT/empty.yaml"
cap="$OUT/capture"
base=(--config "$(cygpath -w "$OUT/empty.yaml")" --server-bind "127.0.0.1:$PORT" --server-metrics-bind "127.0.0.1:$MPORT"
      --server-ui false --model-idle-unload 0 --model-loop-guard off)
cmd=("$EXE" "${base[@]}" "$@")
# A capture holds the process's environment: only these go in.
envs=()
for k in SystemRoot windir SystemDrive PATH PATHEXT TEMP TMP ComSpec ProgramData ProgramFiles NUMBER_OF_PROCESSORS \
         PROCESSOR_ARCHITECTURE USERPROFILE LOCALAPPDATA APPDATA CUDA_PATH; do
  v=$(printenv "$k" 2>/dev/null) && envs+=("$k=$v")
done
for kv in $EXTRA_ENV; do envs+=("$kv"); done
echo "${EXTRA_ENV} ${cmd[*]}" > "$OUT/command.txt"
if [ "$TRACE" = 1 ]; then
  env -i "${envs[@]}" "$NSYS" profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
      --cuda-flush-interval=500 --force-overwrite=true -o "$(cygpath -w "$cap")" "${cmd[@]}" \
      > "$OUT/server.log" 2> "$OUT/server.log.err" &
else
  env -i "${envs[@]}" "${cmd[@]}" > "$OUT/server.log" 2> "$OUT/server.log.err" &
fi
bg=$!
stop_server() {
  local pid
  pid=$(netstat -ano -p TCP | tr -d '\r' | awk -v p=":$PORT" '$1=="TCP" && substr($2, length($2)-length(p)+1)==p && $4=="LISTENING" {print $5; exit}')
  [ -n "$pid" ] && taskkill //PID "$pid" //F > /dev/null 2>&1
}
trap 'stop_server' EXIT
t0=$(date +%s)
until [ "$(curl -s "http://127.0.0.1:$PORT/v1/models" | jq -r .status 2>/dev/null)" = serving ]; do
  kill -0 $bg 2>/dev/null || { echo "server exited before serving"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "no serve in 900 s"; exit 1; }
  sleep 2
done
echo "serving after $(( $(date +%s) - t0 )) s"
ask() { # $1 prompt file or text, $2 max tokens, $3 out
  jq -n --arg m "$MODEL" --arg p "$1" --argjson n "$2" \
    '{model:$m, messages:[{role:"user", content:$p}], max_tokens:$n, temperature:0, stream:false}' |
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @- > "$3"
}
ask "Say hello." 16 "$OUT/warm.json"
PY=$(cygpath -w "$HERE/py/drive.py")
for n in $AT_ONCE; do
  for pass in $(seq 1 "$PASSES"); do
    curl -s "http://127.0.0.1:$MPORT/metrics" > "$OUT/metrics-n$n-$pass-before.txt"
    python -I "$PY" "$PORT" "$MODEL" "$n" "$TOKENS" "$(cygpath -w "$FIX")" "$(cygpath -w "$OUT/drive-n$n-$pass.json")" | tee -a "$OUT/passes.txt"
    curl -s "http://127.0.0.1:$MPORT/metrics" > "$OUT/metrics-n$n-$pass-after.txt"
  done
done
sleep 1.5
stop_server
trap - EXIT
wait $bg
if [ "$TRACE" = 1 ]; then
  "$NSYS" stats -q -r cuda_gpu_trace -f csv --force-export=true -o "$(cygpath -w "$cap")" "$(cygpath -w "$cap").nsys-rep" > /dev/null 2>&1
  rm -f "$cap.nsys-rep" "$cap.sqlite" "$cap.qdstrm"
  ls -la "$OUT" | grep capture
fi
if [ "$TRACE" = 1 ] && [ -n "${BENCH:-}" ]; then
  toks=$(jq -s '[.[].summary.tokens] | add' "$OUT"/drive-*.json)
  warm=$(jq -r '.usage.completion_tokens' "$OUT/warm.json")
  "$BENCH" step-parts --trace "$(cygpath -w "${cap}_cuda_gpu_trace.csv")" --tokens "$toks" --skip "$warm" | tee "$OUT/step-parts.md"
fi
