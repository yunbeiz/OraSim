#!/usr/bin/env bash
# RoboCasa (Cosmos Policy protocol) on the GPUs of one machine: one policy server and WORKERS simulator processes per GPU.
#   bash benchmarks/robocasa/run.sh OraSim/ora_robocasa runs/ora_robocasa_eval --seeds 195,196,197 --trials 50
#   GPUS="0 1 2 3" WORKERS=4 bash benchmarks/robocasa/run.sh <checkpoint folder or Hub id> <output folder> [worker options]
# ROBOCASA_ENV is a script that sets up a RoboCasa environment (robosuite 1.5, robocasa), ROBOCASA_PYTHON its Python, and
# ROBOCASA_CONTROLLERS Cosmos Policy's robocasa_controller_configs.pkl.
# SERVE holds options of the policy server; the default is the released inference (8 chunks averaged, re-plan at every step,
# each action the mean of all chunks that cover its step).
set -euo pipefail
source "$(dirname "$0")/../../setup/env.sh"
CKPT=$1  # a Hub id is downloaded once here, before the servers start
if [ -e "$CKPT" ]; then CKPT=$(realpath "$CKPT"); else CKPT=$(python -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1]))" "$CKPT"); fi
OUT=$(mkdir -p "$2" && realpath "$2"); shift 2; mkdir -p "$OUT/logs" "$OUT/claims" "$OUT/results"
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')} WORKERS=${WORKERS:-8}
SERVE=${SERVE:-"--samples 8 --temperature 1.0 --adaptive 0 --execute 1 --ensemble 0"}
servers=(); trap 'kill "${servers[@]}" 2>/dev/null || true' EXIT
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python -m ora_ft.serve --ckpt "$CKPT" --socket "$OUT/server$g.sock" $SERVE > "$OUT/logs/server$g.log" 2>&1 & servers+=($!)
done
for round in 1 2 3; do
  for c in "$OUT"/claims/*; do k=$(basename "$c"); [ -e "$c" ] && [ "${k%.failed*}" = "$k" ] && [ ! -e "$OUT/results/$k.json" ] && rm -f "$c"; done
  before=$(ls "$OUT/claims" | grep -c '\.failed' || true); pids=()
  for g in $GPUS; do for w in $(seq "$WORKERS"); do
    (set +u; source "$ROBOCASA_ENV" >/dev/null 2>&1; exec env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="$g" MUJOCO_EGL_DEVICE_ID="$g" \
      "${ROBOCASA_PYTHON:-${PY:-python}}" "$REPO/benchmarks/robocasa/worker.py" --out "$OUT" --socket "$OUT/server$g.sock" "$@") > "$OUT/logs/sim_${g}_$w.log" 2>&1 & pids+=($!)
  done; done
  for p in "${pids[@]}"; do wait "$p" || true; done
  after=$(ls "$OUT/claims" | grep -c '\.failed' || true)
  echo "$(date -u +%FT%TZ) round $round: $(ls "$OUT/results" | wc -l) episodes, $((after - before)) failures"
  [ "$after" = "$before" ] && break
done
python "$REPO/benchmarks/robotwin/summary.py" "$OUT"  # per seed, then per task
