"""Closed-loop LIBERO evaluation of a checkpoint on one GPU (a shard of the tasks), results as JSONL.

    CUDA_VISIBLE_DEVICES=0 python -m ora_ft.eval_libero --ckpt <dir> --out <dir> --episodes 50 --shard 0/8

Protocol: the benchmark's fixed initial states 0..episodes-1, 10 settling steps, 256x256 renders, step limits
220 / 280 / 300 / 520 (Spatial / Object / Goal / LIBERO-10), success as LIBERO reports it. `--envs` simulator processes run
episodes of different tasks at the same time, and the policy answers all that wait in one batch. Finished (task, init) pairs
found in the output are skipped, so an interrupted run continues.
"""

import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing.connection import wait
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suites", default=",".join(SUITES))
    p.add_argument("--tasks", default="", help="only these, as libero_10/8,libero_goal/3")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--samples", type=int, default=1, help="chunks drawn and averaged at every step")
    p.add_argument("--medoid", action="store_true", help="take the drawn chunk closest to the others instead of their mean")
    p.add_argument("--adaptive", type=int, choices=(0, 1), default=None, help="raise the temperature while the same codes repeat")
    p.add_argument("--execute", type=int, default=None, help="steps executed before the next prediction (default: the whole chunk)")
    p.add_argument("--ensemble", type=float, default=None, help="average all predictions for a step, weighted exp(-x * age)")
    p.add_argument("--video", type=int, default=0, help="save the first N episodes of each task")
    a = p.parse_args()
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
    from ora_ft.engine import OraEngine, Request
    from ora_ft.libero_env import Simulators, Task

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = {(r["suite"], r["task_id"], r["init"]) for f in out.glob("episodes*.jsonl") for r in map(json.loads, open(f))}
    index, total = map(int, a.shard.split("/"))
    pairs = [(s, t) for s in a.suites.split(",") for t in range(10)]
    # long tasks are spread over the shards
    pairs = [j for k, j in enumerate(pairs) if (k % 10 + k // 10 * 3) % total == index]
    if a.tasks:
        pairs = [(t.split("/")[0], int(t.split("/")[1])) for t in a.tasks.split(",")]
    jobs = []
    for suite, t in pairs:
        todo = [i for i in range(a.episodes) if (suite, t, i) not in done]
        jobs += [(suite, t, todo[s : s + 5]) for s in range(0, len(todo), 5)]
    jobs.sort(key=lambda j: -["libero_spatial", "libero_object", "libero_goal", "libero_10"].index(j[0]))  # the longest first
    tasks = {j[:2]: Task(*j[:2]) for j in jobs}
    simulators = Simulators(min(a.envs, len(jobs)))
    engine = OraEngine(a.ckpt, temperature=a.temperature, max_batch=a.envs, samples=a.samples, adaptive=None if a.adaptive is None else bool(a.adaptive), medoid=a.medoid)
    file = open(out / f"episodes_{index}of{total}.jsonl", "a", buffering=1)

    running, results, busy, batches, steps, t0 = {}, defaultdict(list), 0.0, 0, 0, time.time()

    def assign(k: int) -> None:
        running.pop(k, None)
        if jobs:
            suite, t, inits = jobs.pop(0)
            running[k] = tasks[suite, t]
            simulators.start(simulators.pipes[k], running[k], inits, engine.native, str(out / f"{suite}_{t}"), a.video, execute=a.execute, ensemble=a.ensemble)

    for k in range(len(simulators.pipes)):
        assign(k)
    while running:
        requests, deadline = {}, None
        while len(requests) < max(1, 0.8 * len(running)) and running and (deadline is None or time.time() < deadline):
            waiting = [simulators.pipes[k] for k in running if k not in requests]
            for pipe in wait(waiting, None if deadline is None else max(0.0, deadline - time.time())):
                k = simulators.pipes.index(pipe)
                message = pipe.recv()
                if message[0] == "observation":
                    (image, wrist, state), step = message[1:]
                    requests[k] = Request(str(k), (image, wrist), state, running[k].language, reset=step == 0)
                    deadline = deadline or time.time() + 0.5  # a bigger batch costs little more: wait for most simulators
                elif message[0] == "episode":
                    task, (init, success, count) = running[k], message[1:]
                    file.write(json.dumps(dict(suite=task.suite, task_id=task.index, init=init, success=success, steps=count, language=task.language)) + "\n")
                    results[task.suite, task.index].append(success)
                    if len(results[task.suite, task.index]) % 5 == 0:
                        r = results[task.suite, task.index]
                        print(f"{task.suite} t{task.index}: {sum(r)}/{len(r)}  {time.time() - t0:.0f}s, mean batch {steps / max(batches, 1):.1f}, policy {busy:.0f}s", flush=True)
                else:
                    assign(k)
        if not requests:
            continue
        t1 = time.time()
        answers = engine.step(list(requests.values()))
        busy, batches, steps = busy + time.time() - t1, batches + 1, steps + len(requests)
        for k, (chunk, _) in zip(requests, answers, strict=True):
            simulators.pipes[k].send(chunk)
    simulators.close()
    print("EVAL_SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
