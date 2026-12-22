#!/usr/bin/env python3
"""One simulator process for LIBERO-Plus (10,030 perturbed tasks, one episode each) or LIBERO-PRO, against an Ora policy server.

Run it in the benchmark's environment (its checkout on PYTHONPATH, its LIBERO_CONFIG_PATH). Episodes are claimed one by one, so
any number of processes can share an output folder, and a second start continues.

LIBERO-Plus writes the perturbation's tag into the instruction of every task ("... view 5 15 100 0 0 initstate 0"). As default the
policy gets the base task's instruction instead, and the rewritten one for the Language Instructions category (--instruction raw
gives the benchmark's string unchanged).
"""

import argparse
import ast
import importlib.util
import json
import os
import random
import time
from pathlib import Path

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
_fromstring = np.fromstring
np.fromstring = lambda s, dtype=float, count=-1, sep="", **k: (np.frombuffer(s, dtype=dtype, count=count) if sep == "" and isinstance(s, (bytes, bytearray, memoryview))
                                                              else _fromstring(s, dtype=dtype, count=count, sep=sep, **k))
_spec = importlib.util.spec_from_file_location("ora_client", Path(__file__).resolve().parents[2] / "ora_ft" / "client.py")
ora_client = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ora_client)

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
NO_OP = [0.0] * 6 + [-1.0]


def base_names(libero_root):
    tree = ast.parse((Path(libero_root) / "libero/libero/benchmark/libero_suite_task_map.py").read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "libero_task_map")


def language_of(name):
    """LIBERO's instruction for a task name."""
    if name[0].isupper():
        name = name[name.find("SCENE") + (8 if "SCENE10" in name else 7):]
    return " ".join(name.split("_"))


def episodes(a, bench):
    """(id, suite, task index, init state index, category, instruction or None for the benchmark's own)"""
    out = []
    if a.benchmark == "plus":
        import libero.libero.benchmark as module

        classes, bases = json.load(open(Path(module.__file__).parent / "task_classification.json")), base_names(os.environ["LIBERO_ROOT"])
        for suite in a.suites.split(","):
            category = {r["name"]: r["category"] for r in classes[suite]}
            order = sorted(bases[suite], key=len, reverse=True)
            for i, name in enumerate(bench[suite]().get_task_names()):
                base = next(b for b in order if name == b or name.startswith(b + "_"))
                own = a.instruction == "raw" or category[name] == "Language Instructions"
                out.append((f"{suite}__{i}", suite, i, 0, category[name], None if own else language_of(base)))
    else:  # PRO: suites named <libero suite>_<perturbation>
        for suite in a.suites.split(","):
            for i in range(bench[suite]().get_num_tasks()):
                out += [(f"{suite}__{i}__{k}", suite, i, k, suite.split("_", 2)[-1], None) for k in range(a.inits)]
    random.Random(0).shuffle(out)  # any part of the run is then a fair sample
    return out[: a.max_episodes]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", choices=("plus", "pro"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--suites", default=",".join(MAX_STEPS))
    p.add_argument("--inits", type=int, default=10, help="initial states per LIBERO-PRO task")
    p.add_argument("--instruction", choices=("base", "raw"), default="base")
    p.add_argument("--max-episodes", type=int)
    a = p.parse_args()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()
    for folder in ("claims", "results"):
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    policy, suites = ora_client.OraClient(a.socket), {}
    for key, suite, index, init, category, instruction in episodes(a, bench):
        if (a.out / "results" / f"{key}.json").exists():
            continue
        try:
            os.close(os.open(a.out / "claims" / key, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t0 = time.time()
        row = dict(key=key, suite=suite, task=index, init=init, category=category)
        try:
            b = suites.setdefault(suite, bench[suite]())
            task = b.get_task(index)
            states = b.get_task_init_states(index)
            for attempt in range(5):  # random object placement can fail
                try:
                    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file), camera_heights=256, camera_widths=256)
                    env.seed(7 + attempt)
                    env.reset()
                    break
                except Exception:
                    if attempt == 4:
                        raise
            try:
                obs = env.set_init_state(states[init % len(states)])
                for _ in range(10):
                    obs, _, _, _ = env.step(NO_OP)
                language, limit = instruction or task.language, MAX_STEPS["_".join(suite.split("_")[:2])]
                policy.reset()
                success, steps = False, 0
                while steps < limit and not success:
                    chunk, _ = policy.act(obs, language, seed=1000 + steps)
                    for action in np.clip(chunk[:, :7], -1, 1):
                        obs, _, done, _ = env.step(action.tolist())
                        steps += 1
                        if done or steps >= limit:
                            success = bool(done)
                            break
            finally:
                env.close()
            row.update(success=success, steps=steps, language=language)
        except Exception as error:
            print(f"{key} FAILED {type(error).__name__}: {error}", flush=True)
            (a.out / "claims" / key).rename(a.out / "claims" / f"{key}.failed{int(time.time())}")
            continue
        row["seconds"] = round(time.time() - t0, 1)
        tmp = a.out / "results" / f".{key}.tmp"
        tmp.write_text(json.dumps(row))
        tmp.rename(a.out / "results" / f"{key}.json")
        print(key, category, "ok" if success else "fail", steps, f"{row['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
