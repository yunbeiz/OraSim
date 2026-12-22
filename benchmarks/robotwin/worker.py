#!/usr/bin/env python3
"""One RoboTwin 2.0 simulator process against an Ora policy server (`ora_ft.serve`).

Run it in RoboTwin's environment with RoboTwin's folder as the working directory. Protocol of RoboTwin's script/eval_policy.py:
seeds from 100000 on that the scripted expert solves (precomputed in seeds_100.json, so no motion planner is needed),
its step limits, joint targets, an "unseen" instruction. Episodes are claimed one by one: any number of processes can share an
output folder, and a second start continues.
"""

import argparse
import importlib.util
import json
import os
import random
import time
import zlib
from pathlib import Path

from sim import Episode

_spec = importlib.util.spec_from_file_location("ora_client", Path(__file__).resolve().parents[2] / "ora_ft" / "client.py")
ora_client = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ora_client)


def instruction(task: str, info: dict, pool: str, seed: int) -> str:
    from generate_episode_instructions import generate_episode_descriptions

    state = random.getstate()
    random.seed(zlib.crc32(f"{task}{seed}".encode()))  # the same words for every checkpoint
    choice = random.choice(list(generate_episode_descriptions(task, [info], 100)[0][pool]))
    random.setstate(state)
    return choice


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--configs", default="demo_clean,demo_randomized")
    p.add_argument("--tasks", default="", help="default: all 50")
    p.add_argument("--episodes", type=int, default=100, help="per task and configuration (the official protocol: 100)")
    p.add_argument("--pool", choices=("seen", "unseen"), default="unseen")
    p.add_argument("--seeds", type=Path, default=Path(__file__).with_name("seeds_100.json"))
    a = p.parse_args()
    seeds = json.loads(a.seeds.read_text())
    for folder in ("claims", "results"):
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    policy = ora_client.OraClient(a.socket)
    jobs = [(c, t, k, *seeds[c][t][k]) for k in range(a.episodes) for c in a.configs.split(",") for t in sorted(seeds[c])
            if not a.tasks or t in a.tasks.split(",")]
    for config, task, k, seed, info in jobs:
        key = f"{config}__{task}__{seed}"
        if (a.out / "results" / f"{key}.json").exists():
            continue
        try:
            os.close(os.open(a.out / "claims" / key, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t0, episode = time.time(), None
        try:
            language = instruction(task, info, a.pool, seed)
            episode = Episode(task, config, seed, k)
            policy.reset()
            over, waited = False, 0.0
            while not over:
                pictures, state = episode.observe()
                t1 = time.time()
                chunk, _ = policy.request([pictures[c] for c in ("head_camera", "left_camera", "right_camera")], state, language,
                                          seed=seed + episode.env.take_action_cnt)
                waited += time.time() - t1
                over = any(episode.step(x) for x in chunk)
            row = dict(key=key, config=config, task=task, seed=seed, success=episode.success, steps=int(episode.env.take_action_cnt), language=language,
                       seconds=round(time.time() - t0, 1), policy_seconds=round(waited, 1))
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
