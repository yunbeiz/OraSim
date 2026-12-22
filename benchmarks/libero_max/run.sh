#!/usr/bin/env bash
# LIBERO-MAX (or a subset) on the GPUs of one machine: one policy server and WORKERS simulator processes per GPU.
#   GPUS="0 1 2 3" ONLY=lite_ids.txt bash benchmarks/libero_max/run.sh <checkpoint> <output folder>
# The simulator side runs in LIBERO-MAX's own environment, given by:
#   LIBERO_MAX_REPO                         the benchmark's checkout
#   MAX_PYTHON                              Python of that environment
#   PLUS_ROOT, PLUS_CONFIG / PRO_ROOT, PRO_CONFIG    LIBERO-Plus and LIBERO-PRO checkouts and their LIBERO_CONFIG_PATH
# Starting it again continues: finished cases are skipped. The outputs have the layout of the benchmark's own runners.
# SERVE holds options of the policy server, as SERVE="--samples 8 --temperature 1 --execute 2 --ensemble 0".
set -euo pipefail
source "$(dirname "$0")/../../setup/env.sh"
CKPT=$1 OUT=$2; mkdir -p "$OUT/logs"
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')} WORKERS=${WORKERS:-10}
MANIFEST=${MANIFEST:-$LIBERO_MAX_REPO/benchmark/max8000/libero_max_8000.json}
ARGS=(); [ -n "${ONLY:-}" ] && ARGS+=(--only "$ONLY"); [ -n "${MAX_CASES:-}" ] && ARGS+=(--max-cases "$MAX_CASES")
servers=(); trap 'kill "${servers[@]}" 2>/dev/null || true' EXIT
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python -m ora_ft.serve --ckpt "$CKPT" --socket "$OUT/server$g.sock" ${SERVE:-} > "$OUT/logs/server$g.log" 2>&1 & servers+=($!)
done
for round in 1 2 3; do
  # a claim without DONE is a case that failed or was interrupted
  mkdir -p "$OUT/claims"; for c in "$OUT"/claims/*; do [ -e "$c" ] && [ ! -e "$OUT/cases/$(basename "$c")/DONE" ] && rm -f "$c"; done
  for source in plus pro; do
    if [ $source = plus ]; then root=$PLUS_ROOT config=$PLUS_CONFIG; else root=$PRO_ROOT config=$PRO_CONFIG; fi
    pids=()
    for g in $GPUS; do for w in $(seq "$WORKERS"); do
      env -u LD_LIBRARY_PATH -u VIRTUAL_ENV PYTHONPATH="$root" LIBERO_CONFIG_PATH="$config" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
        MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="$g" CUDA_VISIBLE_DEVICES="$g" \
        "$MAX_PYTHON" "$REPO/benchmarks/libero_max/worker.py" "$MANIFEST" --output-root "$OUT" --socket "$OUT/server$g.sock" --source $source "${ARGS[@]}" \
        > "$OUT/logs/${source}_${g}_$w.log" 2>&1 & pids+=($!)
    done; done
    for p in "${pids[@]}"; do wait "$p" || true; done
  done
  failed=$(find "$OUT/cases" -maxdepth 2 -name FAILED | wc -l); done_=$(find "$OUT/cases" -maxdepth 2 -name DONE | wc -l)
  echo "$(date -u +%FT%TZ) round $round: $done_ done, $failed failed"
  [ "$failed" = 0 ] && break
done
python "$REPO/benchmarks/libero_max/summary.py" "$OUT"
