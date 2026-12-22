"""Publish a run that was recorded where W&B cannot be reached: logs the new lines of its `metrics.jsonl`.

    python tools/mirror_wandb.py <folder with run_meta.json and metrics.jsonl copied from the training machine>

Runs again at any time; `mirrored.txt` in the folder holds the last step already sent.
"""

import json
import sys
from pathlib import Path

import wandb

folder = Path(sys.argv[1])
meta = json.loads((folder / "run_meta.json").read_text())
mark = folder / "mirrored.txt"
last = int(mark.read_text()) if mark.exists() else -1
rows, evals = {}, False
for line in open(folder / "metrics.jsonl"):
    try:
        row = json.loads(line)
    except json.JSONDecodeError:  # the copy ended inside a line
        continue
    if row.get("step", 0) is None:  # evaluations arrive in any order: counted by line, plotted over eval/step
        rows[len(rows)], evals = row, True
    elif "step" in row:
        rows.setdefault(row["step"], {}).update(row)  # after a resume the later value of a step wins
new = [s for s in sorted(rows) if s > last]
if new:
    run = wandb.init(**meta, dir=str(folder), resume="allow")
    if evals:
        run.define_metric("eval/step")
        run.define_metric("eval/*", step_metric="eval/step")
    for s in new:
        run.log({k: v for k, v in rows[s].items() if k not in ("step", "time")}, step=None if evals else s)
    run.finish()
    mark.write_text(str(new[-1]))
print(f"{meta['name']}: {len(new)} new points, last step {new[-1] if new else last}")
