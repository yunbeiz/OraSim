#!/usr/bin/env bash
# Source this before anything else:  source setup/env.sh
# ORA_ROOT holds everything that is not code (venv, caches, data, codecs, runs). Set it in the environment or in
# a git-ignored `.env` at the repo root. The W&B key is read from $ORA_ROOT/.wandb_key (chmod 600) when present.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export REPO
[ -f "$REPO/.env" ] && set -a && . "$REPO/.env" && set +a
: "${ORA_ROOT:?set ORA_ROOT (see setup/env.sh)}"; export ORA_ROOT
export HF_HOME="${HF_HOME:-$ORA_ROOT/hf}" HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$ORA_ROOT/lerobot_data}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ORA_ROOT/uv-cache}" TMPDIR="${ORA_TMPDIR:-$ORA_ROOT/tmp}"
export WANDB_DIR="$ORA_ROOT/wandb" WANDB_CACHE_DIR="$ORA_ROOT/wandb/cache" WANDB_PROJECT="${WANDB_PROJECT:-OraSim}"
export LEROBOT_SRC="$ORA_ROOT/lerobot" LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$ORA_ROOT/libero_config}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ORA_ROOT/triton_cache}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HF_HOME" "$HF_LEROBOT_HOME" "$UV_CACHE_DIR" "$TMPDIR" "$WANDB_DIR" "$ORA_ROOT/runs" "$ORA_ROOT/logs" "$ORA_ROOT/codecs"
[ -f "$ORA_ROOT/.wandb_key" ] && WANDB_API_KEY="$(cat "$ORA_ROOT/.wandb_key")" && export WANDB_API_KEY
[ -d "$ORA_ROOT/venv/bin" ] && export PATH="$ORA_ROOT/venv/bin:$PATH" VIRTUAL_ENV="$ORA_ROOT/venv"
true
