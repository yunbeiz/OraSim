#!/usr/bin/env bash
# One environment for training and LIBERO evaluation, identical on every machine.
#   ORA_ROOT=/data/ora bash setup/install.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
# LeRobot at the head of PR #5763 ("feat(ora): add the Ora policy"), not merged when this was written.
LEROBOT_COMMIT=06eee13130ee39e4b09962ca7c6f15fe1150ae27
TORCH_CUDA=cu128  # cu128 also runs on 535 drivers

cd "$ORA_ROOT"
if [ ! -d lerobot/.git ]; then git init -q lerobot && git -C lerobot remote add origin https://github.com/huggingface/lerobot; fi
if [ "$(git -C lerobot rev-parse HEAD 2>/dev/null)" != "$LEROBOT_COMMIT" ]; then
  git -C lerobot fetch -q --depth 1 origin "$LEROBOT_COMMIT"; git -C lerobot checkout -q FETCH_HEAD
fi
UV="$(command -v uv || ls "$HOME/.local/bin/uv" 2>/dev/null || true)"
if [ -z "$UV" ]; then python3 -m pip install -q --target "$ORA_ROOT/uvtool" uv; UV="$ORA_ROOT/uvtool/bin/uv"; fi
[ -x venv/bin/python ] || "$UV" venv -q --python 3.12 venv
PIP=("$UV" pip install --python "$ORA_ROOT/venv/bin/python")
# MuJoCo stays at 3.3.2: from 3.3.3 on, LIBERO's scenes render with other texture brightness than its demonstrations
# (LIBERO-Object's floor: mean RGB 137/123/110 instead of 188/179/171; the demonstrations have 186/178/168).
# setup/requirements.lock is the full, exact environment (`uv pip freeze`); PYPI_INDEX may name a closer PyPI mirror.
PYPI=(--index "https://download.pytorch.org/whl/$TORCH_CUDA" --default-index "https://pypi.org/simple" --index-strategy unsafe-first-match)
[ -n "${PYPI_INDEX:-}" ] && PYPI=(--index "$PYPI_INDEX" "${PYPI[@]}")
"${PIP[@]}" --no-deps -r "$REPO/setup/requirements.lock" "${PYPI[@]}"
"${PIP[@]}" --no-deps -e lerobot
venv/bin/python - <<'P'
import torch, transformers, peft, accelerate, wandb, lerobot
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count(), "transformers", transformers.__version__,
      "peft", peft.__version__, "accelerate", accelerate.__version__, "wandb", wandb.__version__)
P
echo ORA_INSTALL_DONE
