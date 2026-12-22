#!/usr/bin/env bash
# RoboTwin 2.0 on the GPUs of one machine: one policy server and WORKERS simulator processes per GPU.
#   GPUS="0 1 2 3" bash benchmarks/robotwin/run.sh <checkpoint> <output folder> [--configs demo_clean --episodes 20 ...]
# ROBOTWIN_ROOT is a RoboTwin checkout with its assets, ROBOTWIN_PYTHON the Python of its environment.
# SERVE holds options of the policy server, as SERVE="--samples 8 --temperature 1 --execute 2 --ensemble 0".
set -euo pipefail
source "$(dirname "$0")/../../setup/env.sh"
CKPT=$(realpath "$1") OUT=$(mkdir -p "$2" && realpath "$2"); shift 2; mkdir -p "$OUT/logs" "$OUT/claims" "$OUT/results"
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')} WORKERS=${WORKERS:-8}
servers=(); trap 'kill "${servers[@]}" 2>/dev/null || true' EXIT
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python -m ora_ft.serve --ckpt "$CKPT" --socket "$OUT/server$g.sock" ${SERVE:-} > "$OUT/logs/server$g.log" 2>&1 & servers+=($!)
done
for round in 1 2 3; do
  for c in "$OUT"/claims/*; do k=$(basename "$c"); [ -e "$c" ] && [ "${k%.failed*}" = "$k" ] && [ ! -e "$OUT/results/$k.json" ] && rm -f "$c"; done
  before=$(ls "$OUT/claims" | grep -c '\.failed' || true); pids=()
  for g in $GPUS; do for w in $(seq "$WORKERS"); do
    (cd "$ROBOTWIN_ROOT" && exec env -u LD_LIBRARY_PATH -u VIRTUAL_ENV PYTHONPATH="$REPO/benchmarks/robotwin" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="$g" \
      "$ROBOTWIN_PYTHON" "$REPO/benchmarks/robotwin/worker.py" --out "$OUT" --socket "$OUT/server$g.sock" "$@") > "$OUT/logs/sim_${g}_$w.log" 2>&1 & pids+=($!)
  done; done
  for p in "${pids[@]}"; do wait "$p" || true; done
  after=$(ls "$OUT/claims" | grep -c '\.failed' || true)
  echo "$(date -u +%FT%TZ) round $round: $(ls "$OUT/results" | wc -l) episodes, $((after - before)) failures"
  [ "$after" = "$before" ] && break
done
python "$REPO/benchmarks/robotwin/summary.py" "$OUT"
