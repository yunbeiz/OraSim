#!/usr/bin/env python3
"""One RoboCasa simulator process against an Ora policy server (`ora_ft.serve`), on Cosmos Policy's protocol (see sim.py):
24 tasks x `--trials` episodes for each of `--seeds` (Cosmos Policy reports the mean over seeds 195, 196, 197 with 50 trials).
Episodes are claimed one by one: any number of processes can share an output folder, and a second start continues.
"""

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

from sim import STEP_LIMITS, Episode

_spec = importlib.util.spec_from_file_location("ora_client", Path(__file__).resolve().parents[2] / "ora_ft" / "client.py")
ora_client = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ora_client)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--controllers", default=os.environ.get("ROBOCASA_CONTROLLERS"))
    p.add_argument("--tasks", default="", help="default: all 24")
    p.add_argument("--trials", type=int, default=50, help="per task and seed")
    p.add_argument("--seeds", default="195")
    a = p.parse_args()
    for folder in ("claims", "results"):
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    policy = ora_client.OraClient(a.socket)
    tasks = a.tasks.split(",") if a.tasks else list(STEP_LIMITS)
    jobs = [(int(s), t, i) for s in a.seeds.split(",") for i in range(a.trials) for t in tasks]
    for seed, task, index in jobs:
        key = f"seed{seed}__{task}__{index:02d}"
        if (a.out / "results" / f"{key}.json").exists():
            continue
        try:
            os.close(os.open(a.out / "claims" / key, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t0, episode = time.time(), None
        try:
            episode = Episode(task, seed, index, a.controllers)
            policy.reset()
            over, waited = False, 0.0
            while not over:
                pictures, state = episode.observe()
                t1 = time.time()
                chunk, _ = policy.request(pictures, state, episode.language, seed=seed * 100003 + index * 1009 + episode.steps)
                waited += time.time() - t1
                over = any(episode.step(x) for x in chunk)
            row = dict(key=key, config=f"seed{seed}", task=task, seed=seed, episode=index, success=episode.success, steps=episode.steps,
                       language=episode.language, seconds=round(time.time() - t0, 1), policy_seconds=round(waited, 1))
        except Exception as error:  # noqa: BLE001
            print(f"{key} FAILED {type(error).__name__}: {error}", flush=True)
            (a.out / "claims" / key).rename(a.out / "claims" / f"{key}.failed{int(time.time())}")
            continue
        finally:
            if episode is not None:
                episode.close()
        tmp = a.out / "results" / f".{key}.tmp"
        tmp.write_text(json.dumps(row))
        tmp.rename(a.out / "results" / f"{key}.json")
        print(key, "ok" if row["success"] else "fail", row["steps"], f"{row['seconds']}s (policy {row['policy_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
