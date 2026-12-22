#!/usr/bin/env bash
# Upload a checkpoint folder to a Hub model repo (HF_REPO), without evaluation outputs.
#   bash tools/hf_push.sh <checkpoint folder> <path in repo> [commit message]
# The token is read from $ORA_ROOT/.hf_token (placed by the user, chmod 600) into HF_TOKEN for this command only; it is never
# printed or passed on the command line. HF_REPO names the repo.
set -euo pipefail
source "$(dirname "$0")/../setup/env.sh"
SRC=$1 DEST=$2 MSG=${3:-"upload $2"} REPO=${HF_REPO:?set HF_REPO, as HF_REPO=your-name/your-repo}
[ -s "$ORA_ROOT/.hf_token" ] || { echo "no token at $ORA_ROOT/.hf_token" >&2; exit 1; }
HF_TOKEN="$(cat "$ORA_ROOT/.hf_token")" hf upload "$REPO" "$SRC" "$DEST" --repo-type model \
  --exclude "episodes_*" --exclude "summary.json" --exclude "*.log" --exclude "videos/*" --commit-message "$MSG"
