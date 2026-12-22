#!/usr/bin/env python3
"""Extend seeds_official.json to N expert-solvable seeds per task and configuration, as RoboTwin's script/eval_policy.py picks them.

    cd $ROBOTWIN_ROOT && $ROBOTWIN_PYTHON /path/to/OraSim/benchmarks/robotwin/find_seeds.py --target 100 --workers 4 \
        --out /path/to/OraSim/benchmarks/robotwin/seeds_100.json

RoboTwin's evaluation walks test seeds upward from 100000, runs the scripted expert on each one and keeps the seeds where the expert's
plan succeeds; the policy is then evaluated on exactly those seeds. The seeds already in seeds_official.json are kept, and the search
continues after the largest one. Run it in RoboTwin's environment with RoboTwin's folder as the working directory, like worker.py.
The expert plans its motions with CuRobo, so this needs RoboTwin's full install (worker.py does not).
CuRobo gives up on a plan after 10 s of wall time, and with many processes on one GPU it drops solvable seeds without an
error (16 of 61 in one check). Use few processes per GPU or raise CuRobo's time limit (300 s works), and spot-check a few
official seeds first: the expert should solve them all.
Each (configuration, task) pair is searched by one process; finished pairs are written to the output as they complete, and a second
start continues from the output.
"""

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
FIRST_TEST_SEED = 100000


def search(config: str, task: str, have: list, target: int, limit: int) -> tuple[str, str, list, int]:
    """Entries are [seed, info]: the expert episode's `info`, which the instruction generator reads (as in seeds_official.json)."""
    import importlib

    from sim import env_args

    seeds, seed, tried = list(have), (max(s for s, _ in have) + 1 if have else FIRST_TEST_SEED), 0
    args = env_args(task, config)
    while len(seeds) < target and tried < limit:
        env = getattr(importlib.import_module(f"envs.{task}"), task)()
        try:
            env.setup_demo(now_ep_num=len(seeds), seed=seed, is_test=True, **args)
            info = env.play_once()
            solved = bool(env.plan_success and env.check_success())
        except Exception:  # RoboTwin's UnStableError and planner failures: the seed is skipped, as in eval_policy.py
            solved = False
        finally:
            try:
                env.close_env()
            except Exception:
                pass
        if solved:
            seeds.append([seed, info["info"]])
        seed, tried = seed + 1, tried + 1
    return config, task, seeds, tried


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=Path, default=Path(__file__).with_name("seeds_official.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", type=int, default=100, help="seeds per task and configuration")
    p.add_argument("--configs", default="demo_clean,demo_randomized")
    p.add_argument("--tasks", default="", help="default: every task in --seeds")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=2000, help="most seeds to try per pair")
    a = p.parse_args()
    found = json.loads(a.out.read_text()) if a.out.exists() else json.loads(a.seeds.read_text())
    jobs = []
    for config in a.configs.split(","):
        tasks = a.tasks.split(",") if a.tasks else sorted(found[config])
        for task in tasks:
            have = list(found.setdefault(config, {}).get(task, []))
            if len(have) < a.target:
                jobs.append((config, task, have))
    print(f"{len(jobs)} (configuration, task) pairs to extend to {a.target} seeds", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        futures = [pool.submit(search, c, t, h, a.target, a.limit) for c, t, h in jobs]
        for f in as_completed(futures):
            try:
                config, task, seeds, tried = f.result()
            except Exception:
                traceback.print_exc()
                continue
            found[config][task] = seeds
            a.out.write_text(json.dumps(found, indent=1))
            flag = "" if len(seeds) >= a.target else f"  (only {len(seeds)} after {tried} tries)"
            print(f"{config:16s} {task:32s} {len(seeds)} seeds{flag}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
