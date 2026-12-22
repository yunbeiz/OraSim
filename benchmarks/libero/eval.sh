#!/usr/bin/env bash
# Evaluate a checkpoint on LIBERO with the released inference settings, one shard per GPU, then print the summary.
#   bash benchmarks/libero/eval.sh <checkpoint folder or Hub id> <output folder> [more ora_ft.eval_libero options]
#   GPUS="0 1 2 3" bash benchmarks/libero/eval.sh OraSim/ora_libero runs/ora_libero_eval --episodes 10
set -eo pipefail
CKPT=${1:?checkpoint}; OUT=$(realpath -m "${2:?output folder}"); shift 2
[ -e "$CKPT" ] && CKPT=$(realpath "$CKPT")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source setup/env.sh
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')}
N=$(echo $GPUS | wc -w); i=0
mkdir -p "$OUT/logs"
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python -m ora_ft.eval_libero --ckpt "$CKPT" --out "$OUT" --shard $i/$N \
    --samples 8 --temperature 1.0 --adaptive 0 --execute 1 --ensemble 0 "$@" > "$OUT/logs/shard$i.log" 2>&1 &
  i=$((i + 1))
done
wait
python -m ora_ft.eval_summary "$OUT"
