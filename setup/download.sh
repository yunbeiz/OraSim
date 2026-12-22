#!/usr/bin/env bash
# The released Ora weights in LeRobot format (19 GB) and the demonstrations of a benchmark.
#   bash setup/download.sh                              LIBERO (1.9 GB)
#   bash setup/download.sh lerobot/robotwin_unified     RoboTwin 2.0: 50 clean + 500 randomized demonstrations of 50 tasks (80 GB)
set -euo pipefail
source "$(dirname "$0")/env.sh"
python - "${@:-lerobot/libero}" <<'P'
import os, sys, time
from huggingface_hub import snapshot_download as s
def get(**k):
    for i in range(50):
        try: return s(max_workers=8, **k)
        except Exception as e: print("retry", i, type(e).__name__, str(e)[:200], flush=True); time.sleep(15)
    raise SystemExit("download failed")
for data in sys.argv[1:]:
    print(get(repo_id=data, repo_type="dataset", local_dir=os.path.join(os.environ["HF_LEROBOT_HOME"], data)), flush=True)
print(get(repo_id="lerobot/ora"), flush=True)
P
echo ORA_DOWNLOAD_DONE
