"""Evaluate new checkpoints of one or more runs on one spare GPU, newest first, and log the success rates to W&B.

    CUDA_VISIBLE_DEVICES=7 python tools/eval_watcher.py <run name> [<run name> ...] --episodes 5

Results: runs/<run>/eval/<step>/summary.json, and a W&B run `<run>-eval` in which `_step` is the training step.
`--variant ens --extra "--samples 8 ..."` evaluates with other inference options, into runs/<run>/eval_ens and `<run>-eval_ens`.
`--benchmark robotwin` runs benchmarks/robotwin/run.sh instead: `--episodes` per task and scene type, `--extra` are the policy
server's options, `--envs` the simulator processes.
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ora_ft.eval_summary import summarize
from ora_ft.logger import RunLogger

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--episodes", type=int, default=5)
p.add_argument("--envs", type=int, default=16)
p.add_argument("--every", type=int, default=1, help="only steps divisible by this")
p.add_argument("--free-gb", type=float, default=0, help="on a shared GPU: wait until this much memory is free")
p.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10")
p.add_argument("--variant", default="")
p.add_argument("--lock", help="a file that watchers sharing one GPU take turns on")
p.add_argument("--benchmark", choices=("libero", "robotwin"), default="libero")
p.add_argument("--extra", default="", help="more options of ora_ft.eval_libero")
p.add_argument("--steps", default="", help="only these steps, as 2000,4000")
a = p.parse_args()
folder = f"eval_{a.variant}" if a.variant else "eval"
only = {int(s) for s in a.steps.split(",") if s}



def free_gb() -> float:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", os.environ["CUDA_VISIBLE_DEVICES"]])
    return float(out) / 1024


root, logs, failed = Path(os.environ["ORA_ROOT"]) / "runs", {}, {}
while True:
    todo = []
    for name in a.runs:
        ready = [c for c in (root / name / "checkpoints").glob("[0-9]*") if (c / "pretrained_model" / "config.json").exists() and int(c.name) % a.every == 0 and (not only or int(c.name) in only)
                 and time.time() - c.stat().st_mtime > 60 and not (root / name / folder / c.name / "DONE").exists() and failed.get(c, 0) < 3]
        if ready:
            evaluated = len(list((root / name / folder).glob("*/DONE")))
            todo.append((evaluated, name, max(ready, key=lambda c: int(c.name))))
    if not todo or (a.free_gb and free_gb() < a.free_gb):
        time.sleep(60)
        continue
    _, name, ckpt = min(todo)  # the run with the fewest evaluations, its newest checkpoint
    out, step = root / name / folder / ckpt.name, int(ckpt.name)
    lock = open(a.lock, "a") if a.lock else None
    if lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
    print(f"=== {name} step {step} {time.strftime('%m-%d %H:%M')}", flush=True)
    if a.benchmark == "robotwin":
        env = os.environ | dict(GPUS=os.environ["CUDA_VISIBLE_DEVICES"], WORKERS=str(a.envs), SERVE=a.extra)
        code = subprocess.call(["bash", "benchmarks/robotwin/run.sh", str(ckpt / "pretrained_model"), str(out), "--episodes", str(a.episodes)], env=env)
    else:
        code = subprocess.call([sys.executable, "-m", "ora_ft.eval_libero", "--ckpt", str(ckpt / "pretrained_model"), "--out", str(out), "--suites", a.suites,
                                "--episodes", str(a.episodes), "--envs", str(a.envs), *a.extra.split()])
    if lock:
        lock.close()
    if code:
        failed[ckpt] = failed.get(ckpt, 0) + 1
        print(f"evaluation failed with code {code} ({failed[ckpt]}x)", flush=True)
        time.sleep(120)
        continue
    if a.benchmark == "robotwin":
        rows = json.loads((out / "summary.json").read_text())
        s = {"suites": {k: dict(success=v["average"], n=v["episodes"]) for k, v in rows.items()}}
        s["suites"]["average"] = dict(success=sum(v["success"] for v in s["suites"].values()) / len(rows), n=sum(v["n"] for v in s["suites"].values()))
    else:
        s = summarize(out)
    (out / "DONE").touch()
    if name not in logs:
        logs[name] = RunLogger(root / name / f"{folder}_log", f"{name}-{folder}", vars(a), group="eval", job_type="eval", tags=[a.benchmark], own=True)
        for metric in ("eval/*",):
            if logs[name].run is not None:
                logs[name].run.define_metric("eval/step")
                logs[name].run.define_metric(metric, step_metric="eval/step")
    logs[name].log({f"eval/{k}": v["success"] for k, v in s["suites"].items()} | {"eval/step": step, "eval/episodes": s["suites"]["average"]["n"]})
    print({k: round(v["success"], 1) for k, v in s["suites"].items()}, flush=True)
