#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?Set MODEL to the native H3-Image checkpoint directory}"
: "${OMNI:?Set OMNI to the absolute path to a vLLM-Omni source checkout}"
export PYTHONPATH="$OMNI:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_OMNI_TARGET_DEVICE=npu VLLM_TARGET_DEVICE=npu
export HCCL_DETERMINISTIC=true TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VLLM_USE_LAYERNAME=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HCCL_CONNECT_TIMEOUT=600 HCCL_EXEC_TIMEOUT=900 GLOO_SOCKET_IFNAME=lo
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export ASCEND_CACHE_PATH="${ASCEND_CACHE_PATH:-$PWD/ascend-cache}"
mkdir -p "$ASCEND_CACHE_PATH"
case ${1:-} in
  candidate)
    export RUN=test4
    server=run.py
    mkdir test4 reverse
    ;;
  upstream)
    export RUN=baseline
    server=control.py
    mkdir baseline
    ;;
  cached)
    export RUN=cached
    server=control.py
    mkdir cached
    ;;
  fresh)
    export RUN=fresh
    server=run.py
    mkdir fresh
    ;;
  *)
    echo "Run bash bench.sh candidate or bash bench.sh upstream or bash bench.sh cached or bash bench.sh fresh" >&2
    exit 1
    ;;
esac
args=()
if test "$1" = cached; then args=(default); fi
python -Bu "$server" ${args[@]+"${args[@]}"} > "$RUN/service.log" 2>&1 &
pid=$!
finish() {
  if kill -0 "$pid" 2>/dev/null && test -f "$RUN/port"; then
    python -Bu client.py "$RUN" --no-warmup --count 0 --stop || true
  fi
}
trap finish EXIT
if test "$1" = candidate; then
  python -Bu client.py test4 --size 4096 --count 10
  python analyze.py test4/4096
  python -Bu client.py test4 --size 2048 --count 10
  python analyze.py test4/2048
  cp test4/port reverse/port
  python -Bu reverse.py reverse --size 2048 --count 10
  python analyze.py reverse/2048
  python -Bu reverse.py reverse --size 4096 --count 10 --stop
  python analyze.py reverse/4096
  for size in 2048 4096; do
    python stage_report.py "test4/$size"
    python stage_report.py "reverse/$size" --reverse
    python balance.py "$size" .
  done
elif test "$1" = fresh; then
  python -Bu fresh.py fresh --control --size 2048 --count 10 --stop
elif test "$1" = cached; then
  python -Bu client.py cached --control --size 2048 --count 10 --stop
else
  python -Bu client.py baseline --control --size 2048 --count 10
  python -Bu client.py baseline --control --size 4096 --count 10 --stop
fi
wait "$pid"
trap - EXIT
