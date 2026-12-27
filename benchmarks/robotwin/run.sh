#!/usr/bin/env bash
# RoboTwin 2.0 on the GPUs of one machine: one policy server and WORKERS simulator processes per GPU.
#   bash benchmarks/robotwin/run.sh OraSim/ora_robotwin runs/ora_robotwin_eval                (both scenes, 100 seeds per task)
#   GPUS="0 1 2 3" bash benchmarks/robotwin/run.sh <checkpoint folder or Hub id> <output folder> [--configs demo_clean --episodes 20 ...]
# ROBOTWIN_ROOT is a RoboTwin checkout with its assets, ROBOTWIN_PYTHON the Python of its environment.
# SERVE holds options of the policy server; the default is the released inference (8 chunks averaged, re-plan at every step,
# each action the mean of all chunks that cover its step). WORKERS=3 fits a 40 GB GPU next to its policy server.
set -euo pipefail
source "$(dirname "$0")/../../setup/env.sh"
CKPT=$1  # a Hub id is downloaded once here, before the servers start
if [ -e "$CKPT" ]; then CKPT=$(realpath "$CKPT"); else CKPT=$(python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1]))" "$CKPT"); fi
OUT=$(mkdir -p "$2" && realpath "$2"); shift 2; mkdir -p "$OUT/logs" "$OUT/claims" "$OUT/results"
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')} WORKERS=${WORKERS:-3}
SERVE=${SERVE:-"--samples 8 --temperature 1.0 --adaptive 0 --execute 1 --ensemble 0"}
servers=(); trap 'kill "${servers[@]}" 2>/dev/null || true' EXIT
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python -m ora_ft.serve --ckpt "$CKPT" --socket "$OUT/server$g.sock" $SERVE > "$OUT/logs/server$g.log" 2>&1 & servers+=($!)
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
