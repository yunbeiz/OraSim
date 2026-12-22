"""Success rates of a RoboTwin 2.0 run: per task, and the average over tasks for clean and randomized scenes."""

import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
groups = defaultdict(lambda: defaultdict(list))
for f in (root / "results").glob("*.json"):
    r = json.loads(f.read_text())
    groups[r["config"]][r["task"]].append(r["success"])
out = {}
for config, tasks in sorted(groups.items()):
    rates = {t: 100 * sum(v) / len(v) for t, v in sorted(tasks.items())}
    out[config] = dict(average=round(sum(rates.values()) / len(rates), 1), tasks=len(rates), episodes=sum(map(len, tasks.values())),
                       per_task={t: round(x, 1) for t, x in rates.items()})
    print(f"{config}: {out[config]['average']} ({len(rates)} tasks, {out[config]['episodes']} episodes)")
    for t, x in rates.items():
        print(f"  {t:28s} {x:5.1f}  n={len(tasks[t])}")
(root / "summary.json").write_text(json.dumps(out, indent=1))
