#!/usr/bin/env bash
# LIBERO-Plus or LIBERO-PRO on the GPUs of one machine: one policy server and WORKERS simulator processes per GPU.
#   GPUS="0 1 2 3" bash benchmarks/libero_plus/run.sh plus <checkpoint> <output folder> [worker arguments]
#   GPUS="0 1 2 3" bash benchmarks/libero_plus/run.sh pro  <checkpoint> <output folder> --suites libero_goal_swap,... --inits 10
# SIM_PYTHON, PLUS_ROOT / PLUS_CONFIG, PRO_ROOT / PRO_CONFIG describe the simulator side (as in benchmarks/libero_max/run.sh);
# LIBERO_ROOT is the original LIBERO checkout (names of the base tasks).
# SERVE holds options of the policy server, as SERVE="--samples 8 --temperature 1 --execute 2 --ensemble 0".
set -euo pipefail
source "$(dirname "$0")/../../setup/env.sh"
KIND=$1 CKPT=$2 OUT=$3; shift 3; mkdir -p "$OUT/logs" "$OUT/claims" "$OUT/results"
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')} WORKERS=${WORKERS:-10} SIM_PYTHON=${SIM_PYTHON:-$MAX_PYTHON}
if [ "$KIND" = plus ]; then root=$PLUS_ROOT config=$PLUS_CONFIG; else root=$PRO_ROOT config=$PRO_CONFIG; fi
servers=(); trap 'kill "${servers[@]}" 2>/dev/null || true' EXIT
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python -m ora_ft.serve --ckpt "$CKPT" --socket "$OUT/server$g.sock" ${SERVE:-} > "$OUT/logs/server$g.log" 2>&1 & servers+=($!)
done
for round in 1 2 3; do
  for c in "$OUT"/claims/*; do k=$(basename "$c"); [ -e "$c" ] && [ "${k%.failed*}" = "$k" ] && [ ! -e "$OUT/results/$k.json" ] && rm -f "$c"; done
  before=$(ls "$OUT/claims" | grep -c '\.failed' || true); pids=()
  for g in $GPUS; do for w in $(seq "$WORKERS"); do
    env -u LD_LIBRARY_PATH -u VIRTUAL_ENV PYTHONPATH="$root" LIBERO_CONFIG_PATH="$config" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
      MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="$g" CUDA_VISIBLE_DEVICES="$g" \
      "$SIM_PYTHON" "$REPO/benchmarks/libero_plus/worker.py" --benchmark "$KIND" --out "$OUT" --socket "$OUT/server$g.sock" "$@" > "$OUT/logs/sim_${g}_$w.log" 2>&1 & pids+=($!)
  done; done
  for p in "${pids[@]}"; do wait "$p" || true; done
  after=$(ls "$OUT/claims" | grep -c '\.failed' || true)
  echo "$(date -u +%FT%TZ) round $round: $(ls "$OUT/results" | wc -l) episodes, $((after - before)) failures"
  [ "$after" = "$before" ] && break
done
python "$REPO/benchmarks/libero_plus/summary.py" "$OUT"
