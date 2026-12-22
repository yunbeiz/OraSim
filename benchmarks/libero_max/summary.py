"""Base and Dynamic success of a LIBERO-MAX run, overall and per event.

Counts every evaluated pair, as the benchmark's end-to-end outcomes do: a case whose event was never reached has no paired
summary but still has both outcomes.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])
pairs, notes = defaultdict(list), Counter()
for case in sorted((root / "cases").iterdir()):
    if not (case / "DONE").exists():
        notes["not finished"] += 1
        continue
    file = case / "paired_summary.json"
    result = json.loads((file if file.exists() else case / "status.json").read_text())
    if not file.exists():
        notes[result.get("terminal_status", "no summary")] += 1
    if result.get("control_success") is None or result.get("intervention_success") is None:
        notes["no outcome"] += 1
        continue
    pairs[json.loads((case / "scenario.json").read_text())["change_type"]].append((bool(result["control_success"]), bool(result["intervention_success"])))
table = {}
for name, rows in [*sorted(pairs.items()), ("all", [p for v in pairs.values() for p in v])]:
    n = max(len(rows), 1)
    base, dynamic = 100 * sum(b for b, _ in rows) / n, 100 * sum(d for _, d in rows) / n
    table[name] = dict(n=len(rows), base=round(base, 1), dynamic=round(dynamic, 1))
    print(f"{name:24s} n={len(rows):5d}  Base {base:5.1f}  Dynamic {dynamic:5.1f}  difference {dynamic - base:+5.1f}")
print("notes:", dict(notes))
(root / "summary.json").write_text(json.dumps(dict(events=table, notes=notes), indent=1))
