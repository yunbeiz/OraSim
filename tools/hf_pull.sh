#!/usr/bin/env bash
# Download a checkpoint folder from a Hub model repo (HF_REPO).
#   bash tools/hf_pull.sh <path in repo> <local folder>
# Token as in tools/hf_push.sh ($ORA_ROOT/.hf_token, never printed).
set -euo pipefail
source "$(dirname "$0")/../setup/env.sh"
SRC=${1%/} OUT=$2 REPO=${HF_REPO:?set HF_REPO, as HF_REPO=your-name/your-repo}
[ -s "$ORA_ROOT/.hf_token" ] || { echo "no token at $ORA_ROOT/.hf_token" >&2; exit 1; }
STAGE="$ORA_ROOT/tmp/hf_pull_$$"
HF_TOKEN="$(cat "$ORA_ROOT/.hf_token")" hf download "$REPO" --repo-type model --include "$SRC/*" --local-dir "$STAGE" > /dev/null
mkdir -p "$(dirname "$OUT")" && rm -rf "$OUT" && mv "$STAGE/$SRC" "$OUT" && rm -rf "$STAGE"
ls -la "$OUT"
