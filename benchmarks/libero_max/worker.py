#!/usr/bin/env python3
"""One LIBERO-MAX simulator process: takes cases from a manifest and evaluates Base and Dynamic with an Ora policy server.

Follows the benchmark's own persistent runners (scripts/run_*_persistent_shard.py): same environments, paired protocol,
step limits, trace files and outcome classification. Run it in the benchmark's environment, with LIBERO-MAX's checkout in
LIBERO_MAX_REPO. One thing differs for a policy with memory: while Dynamic replays the actions Base executed before the
event, the policy still reads those observations, so that both arms reach the event in the same state. A policy with a
conversation is made to write the codes it wrote in Base; without history only the predictions that are averaged with
later ones carry over, and the same seeds give them again.
"""

import argparse
import collections
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
_fromstring = np.fromstring


def _fromstring_compat(string, dtype=float, count=-1, sep="", **kwargs):
    if sep == "" and isinstance(string, (bytes, bytearray, memoryview)):
        return np.frombuffer(string, dtype=dtype, count=count)
    return _fromstring(string, dtype=dtype, count=count, sep=sep, **kwargs)


np.fromstring = _fromstring_compat
REPO = Path(os.environ["LIBERO_MAX_REPO"])
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

from libero_max.cosmos_integration import CosmosInterventionEnv  # noqa: E402
from libero_max.env_factory import create_libero_env_with_retry  # noqa: E402
from libero_max.manifest import load_manifest  # noqa: E402
from libero_max.pro_runtime import wrap_case_env  # noqa: E402
from libero_max.substrate import load_case_task  # noqa: E402
from summarize_cosmos_paired_smoke import classify_persistent_pair  # noqa: E402

_spec = importlib.util.spec_from_file_location("ora_client", Path(__file__).resolve().parents[2] / "ora_ft" / "client.py")
ora_client = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ora_client)

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
NO_OP = [0.0] * 6 + [-1.0]


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_case(case, case_dir, policy, suites, interval):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task, initial_states = load_case_task(case, benchmark, suites)
    seed, limit = int(case["policy_seed"]), MAX_STEPS[case["task_suite_name"]]
    rows, base_codes = {}, {}

    def create():
        env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                                 camera_heights=256, camera_widths=256)
        env.seed(seed)
        return env, task.language

    for arm in ("control", "intervention"):
        trace = case_dir / arm / "trace.jsonl"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_text("", encoding="utf-8")
        env, language = create_libero_env_with_retry(create, policy_seed=seed, reseed=np.random.seed)
        env = wrap_case_env(env, case)
        env.seed(seed)
        wrapped = CosmosInterventionEnv(env=env, task_description=language, scenario=case["scenario"], arm=arm, trace_path=trace,
                                        original_task_index=case["task_index"], init_state_index=case["init_state_index"])
        wrapped.configure_episode(task_suite_name=case["task_suite_name"], policy_seed=seed, query_interval=interval, max_policy_steps=limit)
        recorded = {q["policy_step"]: q["actions"] for q in rows.get("control", {}).get("policy_queries", [])}
        policy.reset()
        success, plan = False, collections.deque()
        try:
            wrapped.reset()
            observation = wrapped.set_init_state(initial_states[case["init_state_index"]])
            for total in range(limit + wrapped.warmup_steps):
                if total < wrapped.warmup_steps:
                    observation, _, _, _ = wrapped.step(NO_OP)
                    continue
                if not plan:
                    instruction = wrapped.runtime.current_instruction
                    step = max(0, wrapped.total_env_steps - wrapped.warmup_steps)
                    if arm == "intervention" and not wrapped.runtime.applied and recorded:
                        if step not in recorded:
                            raise RuntimeError(f"control trace missing query step {step}")
                        policy.act(observation, instruction, forced=None if policy.info["markov"] else base_codes[step], seed=seed + step)
                        actions, source = np.asarray(recorded[step], dtype=np.float32), "control_replay"
                    else:
                        chunk, codes = policy.act(observation, instruction, seed=seed + step)
                        actions, source = np.clip(chunk[:interval, :7], -1, 1).astype(np.float32), "model"
                        if arm == "control":
                            base_codes[step] = codes
                    wrapped.record_policy_query(actions, instruction=instruction, source=source)
                    plan.extend(actions)
                observation, _, done, _ = wrapped.step(np.asarray(plan.popleft()).tolist())
                if done:
                    success = True
                    break
            rows[arm] = wrapped.record_outcome(success)
        finally:
            env.close()
    return classify_persistent_pair(rows["control"], rows["intervention"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--only", type=Path, help="file with the case ids to run")
    p.add_argument("--source", choices=("plus", "pro"), help="run only cases built on this benchmark (they need different LIBERO checkouts)")
    p.add_argument("--max-cases", type=int)
    a = p.parse_args()
    cases = load_manifest(a.manifest)["cases"]
    if a.source:
        cases = [c for c in cases if c["case_id"].startswith("pro-") == (a.source == "pro")]
    if a.only:
        keep = set(a.only.read_text().split())
        cases = [c for c in cases if c["case_id"] in keep]
    cases = cases[: a.max_cases]
    claims = a.output_root / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    policy = ora_client.OraClient(a.socket)
    if policy.info["native"]:
        raise SystemExit("this runner plays LIBERO's own 7-D actions")
    suites = {}
    for case in cases:
        case_dir = a.output_root / "cases" / case["case_id"]
        if (case_dir / "DONE").exists():
            continue
        try:  # work stealing: the first process to create the claim runs the case
            os.close(os.open(claims / case["case_id"], os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        for stale in ("DONE", "FAILED", "paired_summary.json"):
            (case_dir / stale).unlink(missing_ok=True)
        write_json(case_dir / "scenario.json", case["scenario"])
        t0, status = time.time(), {"case_id": case["case_id"]}
        try:
            summary, terminal = run_case(case, case_dir, policy, suites, policy.info["execute"])
            if summary is not None:
                write_json(case_dir / "paired_summary.json", summary)
            write_json(case_dir / "status.json", {**status, **(terminal or {}), "seconds": round(time.time() - t0, 1)})
            (case_dir / "DONE").touch()
            print(f"{case['case_id']} completed {time.time() - t0:.0f}s", flush=True)
        except Exception as error:
            write_json(case_dir / "status.json", {**status, "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
            (case_dir / "FAILED").touch()
            print(f"{case['case_id']} FAILED {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    main()
