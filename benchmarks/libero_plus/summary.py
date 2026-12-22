"""Success rates of a LIBERO-Plus or LIBERO-PRO run by suite and perturbation."""

import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads(f.read_text()) for f in (root / "results").glob("*.json")]
out = {}
for field in ("suite", "category"):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r["success"])
    for name, v in sorted(groups.items()):
        out[f"{field}/{name}"] = dict(n=len(v), success=round(100 * sum(v) / len(v), 1))
out["all"] = dict(n=len(rows), success=round(100 * sum(r["success"] for r in rows) / max(len(rows), 1), 1))
for name, v in out.items():
    print(f"{name:36s} n={v['n']:6d}  {v['success']:5.1f}")
(root / "summary.json").write_text(json.dumps(out, indent=1))
