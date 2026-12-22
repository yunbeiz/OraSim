#!/usr/bin/env python3
"""Extend seeds_official.json to N expert-solvable seeds per task and configuration, as RoboTwin's script/eval_policy.py picks them.

    cd $ROBOTWIN_ROOT && $ROBOTWIN_PYTHON /path/to/OraSim/benchmarks/robotwin/find_seeds.py --target 100 --workers 16 --gpus 0,1,2,3,4,5,6,7 \\
        --out /path/to/OraSim/benchmarks/robotwin/seeds_100.json

RoboTwin's evaluation walks test seeds upward from 100000, runs the scripted expert on each one and keeps the seeds where the expert's
plan succeeds; the policy is then evaluated on exactly those seeds. The seeds already in seeds_official.json are kept, and the search
continues after the largest one. Run it in RoboTwin's environment with RoboTwin's folder as the working directory, like worker.py.
The expert plans its motions with CuRobo, so this needs RoboTwin's full install (worker.py does not).

CuRobo gives up on a plan after 10 s of wall time by default. With several processes on one GPU that drops solvable seeds without an
error (16 of 61 in one check), so the limit is raised to --plan-timeout (300 s); RoboTwin still makes at most 10 attempts per plan.
Check the setup first with --verify 2: the expert should solve (nearly) all listed official seeds.

One process searches one (configuration, task) pair and saves its progress after every seed to <out>.parts/, so a restart continues
where it stopped; finished pairs are merged into --out.
A pair whose expert rarely succeeds (put_object_cabinet: about 1 seed in 7 to 14) holds one process for hours; --chunk 25
searches every remaining pair in blocks of 25 seeds on all workers at once, with the same result.
"""

import argparse
import json
import multiprocessing
import os
import sys
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
FIRST_TEST_SEED = 100000


def raise_plan_timeout(seconds: float) -> None:
    """Make CuRobo's MotionGenPlanConfig default to `seconds` of planning time (RoboTwin's planner leaves the default, 10 s)."""
    try:
        import curobo.wrap.reacher.motion_gen as motion_gen
    except ImportError:
        return
    base = motion_gen.MotionGenPlanConfig
    if getattr(base, "_find_seeds_timeout", None) == seconds:
        return

    class PlanConfig(base):
        _find_seeds_timeout = seconds

        def __init__(self, *args, timeout: float = seconds, **kwargs):
            super().__init__(*args, timeout=timeout, **kwargs)

    motion_gen.MotionGenPlanConfig = PlanConfig


def init_worker(gpus: list, counter) -> None:
    """Give each worker process one GPU, round robin, before it touches CUDA."""
    with counter.get_lock():
        k = counter.value
        counter.value += 1
    if gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[k % len(gpus)]


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def search(config: str, task: str, have: list, start: int, tried: int, target: int, limit: int, part: Path,
           plan_timeout: float) -> tuple[str, str, list, int]:
    """Entries are [seed, info]: the expert episode's `info`, which the instruction generator reads (as in seeds_official.json)."""
    raise_plan_timeout(plan_timeout)
    import importlib

    from sim import env_args

    seeds, seed = list(have), start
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
        save(part, {"seeds": seeds, "next": seed, "tried": tried})
    return config, task, seeds, tried


def search_chunk(config: str, task: str, start: int, length: int, plan_timeout: float) -> tuple[str, str, int, list]:
    """Try every seed in [start, start + length) and return the solvable ones, in order (for --chunk)."""
    raise_plan_timeout(plan_timeout)
    import importlib

    from sim import env_args

    args, solved = env_args(task, config), []
    for seed in range(start, start + length):
        env = getattr(importlib.import_module(f"envs.{task}"), task)()
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
            info = env.play_once()
            if env.plan_success and env.check_success():
                solved.append([seed, info["info"]])
        except Exception:
            pass
        finally:
            try:
                env.close_env()
            except Exception:
                pass
    return config, task, start, solved


def verify(config: str, task: str, seeds: list, plan_timeout: float) -> tuple[str, str, int, int]:
    """Run the expert on seeds that are listed as solvable and count how many it solves here."""
    raise_plan_timeout(plan_timeout)
    import importlib

    from sim import env_args

    args, solved = env_args(task, config), 0
    for k, (seed, _) in enumerate(seeds):
        env = getattr(importlib.import_module(f"envs.{task}"), task)()
        try:
            env.setup_demo(now_ep_num=k, seed=seed, is_test=True, **args)
            env.play_once()
            solved += bool(env.plan_success and env.check_success())
        except Exception:
            pass
        finally:
            try:
                env.close_env()
            except Exception:
                pass
    return config, task, solved, len(seeds)


def search_in_chunks(jobs: list, found: dict, a, pool_args: dict) -> None:
    """Search each pair's seeds in blocks of a.chunk, many blocks at once. A pair is done when the blocks finished without a
    gap from its first unsearched seed hold enough solvable seeds; those are taken in seed order, so the result is the
    same as the one-by-one search. Finished blocks are saved to <pair>.chunks.json, so a restart repeats none."""
    C, state = a.chunk, {}
    for config, task, have, start, tried, part in jobs:
        file = part.with_name(part.stem + ".chunks.json")
        saved = json.loads(file.read_text()) if file.exists() else dict(base=start, done={})
        state[(config, task)] = dict(have=have, base=saved["base"], done=saved["done"], file=file, left=a.limit - tried, open=True)

    def prefix(st):
        got, s = [], st["base"]
        while str(s) in st["done"]:
            got, s = got + st["done"][str(s)], s + C
        return got, s - st["base"]

    def close(key, st):
        got, span = prefix(st)
        if len(st["have"]) + len(got) >= a.target or span >= st["left"]:
            seeds = (st["have"] + got)[: a.target]
            found[key[0]][key[1]], st["open"] = seeds, False
            save(a.out, found)
            flag = "" if len(seeds) >= a.target else f"  (only {len(seeds)} within the limit)"
            print(f"{key[0]:16s} {key[1]:32s} {len(seeds)} seeds{flag}", flush=True)

    for key, st in state.items():
        close(key, st)
    nxt = {key: st["base"] for key, st in state.items()}
    busy = {key: 0 for key in state}

    def blocks_wanted(key, st):
        """Blocks this pair still needs beyond those finished or running, from its solvable rate so far (blocks
        running count at 80%). A free worker goes to the pair that needs the most, so no pair takes every worker."""
        got, _ = prefix(st)
        solved = sum(len(v) for v in st["done"].values())
        rate = max((solved + 1) / (len(st["done"]) * C + 2), 0.02)
        missing = a.target - len(st["have"]) - solved - 0.8 * busy[key] * C * rate
        return missing / (C * rate)

    with ProcessPoolExecutor(**pool_args) as pool:
        running = {}

        def fill():
            while len(running) < a.workers:
                best = None
                for key, st in state.items():
                    s = nxt[key]
                    while str(s) in st["done"]:
                        s += C
                    nxt[key] = s
                    if not st["open"] or s - st["base"] >= st["left"]:
                        continue
                    wanted = blocks_wanted(key, st)
                    if best is None or wanted > best[0]:
                        best = (wanted, key, s)
                if best is None:
                    return
                _, key, s = best
                nxt[key], busy[key] = s + C, busy[key] + 1
                running[pool.submit(search_chunk, key[0], key[1], s, C, a.plan_timeout)] = key

        fill()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                key = running.pop(f)
                busy[key] -= 1
                try:
                    _, _, start, solved = f.result()
                except Exception:
                    traceback.print_exc()
                    continue
                st = state[key]
                st["done"][str(start)] = solved
                save(st["file"], dict(base=st["base"], done=st["done"]))
                if st["open"]:
                    close(key, st)
            fill()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=Path, default=Path(__file__).with_name("seeds_official.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--target", type=int, default=100, help="seeds per task and configuration")
    p.add_argument("--configs", default="demo_clean,demo_randomized")
    p.add_argument("--tasks", default="", help="default: every task in --seeds")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=2000, help="most seeds to try per pair")
    p.add_argument("--plan-timeout", type=float, default=300.0, help="seconds CuRobo may spend on one plan")
    p.add_argument("--gpus", default="", help="comma-separated GPU ids shared out over the workers (default: as visible)")
    p.add_argument("--chunk", type=int, default=0,
                   help="split each pair's seeds into blocks of this size searched in parallel (for slow pairs); 0: one process per pair")
    p.add_argument("--verify", type=int, default=0, help="only re-run the expert on the first N listed seeds of each pair and report")
    a = p.parse_args()
    pool_args = dict(max_workers=a.workers, initializer=init_worker,
                     initargs=([g for g in a.gpus.split(",") if g], multiprocessing.Value("i", 0)))
    if a.verify:
        listed = json.loads(a.seeds.read_text())
        pairs = [(c, t, listed[c][t][: a.verify]) for c in a.configs.split(",") for t in (a.tasks.split(",") if a.tasks else sorted(listed[c]))]
        total = agree = 0
        with ProcessPoolExecutor(**pool_args) as pool:
            for f in as_completed([pool.submit(verify, c, t, s, a.plan_timeout) for c, t, s in pairs]):
                config, task, solved, n = f.result()
                total, agree = total + n, agree + solved
                print(f"{config:16s} {task:32s} {solved}/{n} listed seeds solved", flush=True)
        print(f"VERIFY {agree}/{total} ({100 * agree / max(total, 1):.0f}%)", flush=True)
        return
    found = json.loads(a.out.read_text()) if a.out.exists() else json.loads(a.seeds.read_text())
    parts = a.out.parent / (a.out.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for config in a.configs.split(","):
        tasks = a.tasks.split(",") if a.tasks else sorted(found[config])
        for task in tasks:
            have = list(found.setdefault(config, {}).get(task, []))
            start, tried = (max(s for s, _ in have) + 1 if have else FIRST_TEST_SEED), 0
            part = parts / f"{config}__{task}.json"
            if part.exists():  # an earlier, unfinished search of this pair
                saved = json.loads(part.read_text())
                if len(saved["seeds"]) >= len(have):
                    have, start, tried = saved["seeds"], saved["next"], saved["tried"]
            if len(have) < a.target and tried < a.limit:
                jobs.append((config, task, have, start, tried, part))
            elif len(have) > len(found[config].get(task, [])):
                found[config][task] = have
    save(a.out, found)
    print(f"{len(jobs)} (configuration, task) pairs to extend to {a.target} seeds", flush=True)
    if a.chunk:
        search_in_chunks(jobs, found, a, pool_args)
        return
    with ProcessPoolExecutor(**pool_args) as pool:
        futures = [pool.submit(search, c, t, h, s0, n0, a.target, a.limit, part, a.plan_timeout) for c, t, h, s0, n0, part in jobs]
        for f in as_completed(futures):
            try:
                config, task, seeds, tried = f.result()
            except Exception:
                traceback.print_exc()
                continue
            found[config][task] = seeds
            save(a.out, found)
            flag = "" if len(seeds) >= a.target else f"  (only {len(seeds)} after {tried} tries)"
            print(f"{config:16s} {task:32s} {len(seeds)} seeds{flag}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
