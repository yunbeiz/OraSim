"""Summarize evaluation JSONL files: success per suite with Wilson 95% intervals; optionally logged to a training run."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def summarize(folder: str | Path) -> dict:
    rows = {}
    for f in sorted(Path(folder).glob("episodes*.jsonl")):
        for r in map(json.loads, open(f)):
            rows[(r["suite"], r["task_id"], r["init"])] = r["success"]
    suites, tasks = defaultdict(list), defaultdict(list)
    for (s, t, _), ok in rows.items():
        suites[s].append(ok)
        tasks[f"{s}/{t}"].append(ok)
    out = {s: dict(success=100 * sum(v) / len(v), n=len(v), ci=[round(100 * x, 1) for x in wilson(sum(v), len(v))]) for s, v in sorted(suites.items())}
    out["average"] = dict(success=sum(v["success"] for v in out.values()) / max(len(out), 1), n=len(rows))
    return dict(suites=out, tasks={k: [sum(v), len(v)] for k, v in sorted(tasks.items())})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--run-dir", help="training run to log the result to")
    p.add_argument("--step", type=int)
    a = p.parse_args()
    s = summarize(a.folder)
    json.dump(s, open(Path(a.folder) / "summary.json", "w"), indent=1)
    for k, v in s["suites"].items():
        print(f"{k:16s} {v['success']:5.1f}  n={v['n']} {v.get('ci', '')}")
    worst = sorted(s["tasks"].items(), key=lambda kv: kv[1][0] / kv[1][1])[:5]
    print("worst:", ", ".join(f"{k} {a_}/{b}" for k, (a_, b) in worst))
