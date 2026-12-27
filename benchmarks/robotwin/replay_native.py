"""How many RoboTwin demonstrations still succeed in Ora's native 20-D contract (TCP poses, IK back to joints), with and
without Ora's released action codec? Same demonstrations and setup as replay_codec.py.

    cd <RoboTwin> && <RoboTwin python> replay_native.py --demos <folder with <task>/aloha-agilex_clean_50> --out <file.jsonl> \\
        --modes none ee <ora codec folder> <joint codec folder> --lerobot <LeRobot checkout> --per-task 10 --shard 0/8

`none` replays the recorded joint targets. `ee` turns them into TCP poses and back by IK from the replay's own joints.
A 20-D codec (Ora's release) encodes every 5 poses relative to the replay's state at the chunk's start, decodes, and IK
follows; a 14-D codec does the same with joints (replay_codec.py). Also logs how far our forward kinematics is from the
simulator's own TCP pose at the first step (fk_err, m).
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import transforms3d as t3d
from sim import Episode


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


p = argparse.ArgumentParser()
p.add_argument("--demos", required=True)
p.add_argument("--out", required=True)
p.add_argument("--modes", nargs="+", default=["none", "ee"])
p.add_argument("--lerobot", required=True)
p.add_argument("--tasks", default="")
p.add_argument("--per-task", type=int, default=10)
p.add_argument("--shard", default="0/1")
a = p.parse_args()

kin = load("robotwin_kin", Path(__file__).resolve().parents[2] / "ora_ft" / "robotwin_kin.py")
codec_module = load("action_codec_ora", Path(a.lerobot) / "src/lerobot/policies/ora/action_codec_ora.py")
codecs = {m: m if m in ("none", "ee") else codec_module.load_ora_codec(m) for m in a.modes}
names = {m: m if m in ("none", "ee") else Path(m).name for m in a.modes}
JOINTS = np.array([True] * 6 + [False] + [True] * 6 + [False])


def relative(target20: np.ndarray, anchor20: np.ndarray) -> np.ndarray:
    out = target20.copy()
    for c in (0, 10):
        out[..., c : c + 3] = target20[..., c : c + 3] - anchor20[..., c : c + 3]
        out[..., c + 3 : c + 9] = kin.rot6d(kin.rot6d_to_matrix(target20[..., c + 3 : c + 9]) @ np.swapaxes(kin.rot6d_to_matrix(anchor20[..., c + 3 : c + 9]), -1, -2))
    return out


def absolute(relative20: np.ndarray, anchor20: np.ndarray) -> np.ndarray:
    out = relative20.copy()
    for c in (0, 10):
        out[..., c : c + 3] = anchor20[..., c : c + 3] + relative20[..., c : c + 3]
        out[..., c + 3 : c + 9] = kin.rot6d(kin.rot6d_to_matrix(relative20[..., c + 3 : c + 9]) @ kin.rot6d_to_matrix(anchor20[..., c + 3 : c + 9]))
    return out


def chunk_for(mode, codec, targets14: np.ndarray, state14: np.ndarray):
    """Joint targets to send for 5 recorded targets, and the largest IK error."""
    if mode == "none":
        return targets14, 0.0
    if mode != "ee" and codec.action_dim == 14:
        rel = np.where(JOINTS, targets14 - state14, targets14).astype(np.float32)
        back = codec.decode(codec.encode(torch.from_numpy(rel)[None]))[0].numpy()
        return np.where(JOINTS, back + state14, back.clip(0, 1)), 0.0
    poses = kin.native20(targets14)
    if mode != "ee":
        anchor = kin.native20(state14)[None].repeat(len(poses), 0)
        rel = relative(poses, anchor).astype(np.float32)
        poses = absolute(codec.decode(codec.encode(torch.from_numpy(rel)[None]))[0].numpy().astype(np.float64), anchor)
    out, current, worst = [], state14, 0.0
    for pose in poses:  # each IK starts from the previous solution, as the robot will follow them in turn
        current, (ep, er) = kin.joint14(pose, current)
        out.append(current)
        worst = max(worst, ep)
    return np.stack(out), worst


def fk_error(episode) -> float:
    """Distance between our TCP (through the left arm's entity pose) and the simulator's, over both arms (m)."""
    robot, state = episode.env.robot, episode.state().astype(np.float64)
    origin = robot.left_entity_origion_pose
    world = np.eye(4)
    world[:3, :3], world[:3, 3] = t3d.quaternions.quat2mat(origin.q), origin.p
    errors = []
    for arm, joints, sim in (("left", slice(0, 6), robot.get_left_tcp_pose()), ("right", slice(7, 13), robot.get_right_tcp_pose())):
        ours = world @ kin.footprint(arm, kin.fk(state[joints]))
        errors.append(float(np.linalg.norm(ours[:3, 3] - np.asarray(sim[:3]))))
    return max(errors)


root, out = Path(a.demos), Path(a.out)
tasks = a.tasks.split(",") if a.tasks else sorted(d.name for d in root.iterdir() if (d / "aloha-agilex_clean_50/seed.txt").exists())
done = {tuple(json.loads(x)[k] for k in ("task", "demo", "mode")) for x in open(out)} if out.exists() else set()
jobs = [(t, i, m) for i in range(a.per_task) for t in tasks for m in a.modes]
index, total = map(int, a.shard.split("/"))
for task, i, mode in jobs[index::total]:
    if (task, i, names[mode]) in done:
        continue
    folder = root / task / "aloha-agilex_clean_50"
    targets = h5py.File(folder / f"data/episode{i}.hdf5")["joint_action/vector"][1:]
    t0, episode, row = time.time(), None, {}
    try:
        episode = Episode(task, "demo_clean", int((folder / "seed.txt").read_text().split()[i]))
        row["fk_err"] = round(fk_error(episode), 6)
        targets = np.concatenate([targets, np.repeat(targets[-1:], (-len(targets)) % 5 + 10, 0)])
        worst = 0.0
        for s in range(0, len(targets), 5):
            chunk, err = chunk_for(mode, codecs[mode], targets[s : s + 5].astype(np.float64), episode.state().astype(np.float64))
            worst = max(worst, err)
            if any(episode.step(x) for x in chunk):
                break
        row |= dict(success=episode.success, steps=episode.env.take_action_cnt, length=len(targets), ik_err=round(worst, 6))
    except Exception as e:  # noqa: BLE001
        row |= dict(success=None, error=repr(e)[:300])
    if episode is not None:
        episode.close()
    with open(out, "a") as f:
        f.write(json.dumps(dict(task=task, demo=i, mode=names[mode], seconds=round(time.time() - t0, 1)) | row) + "\n")
    print(task, i, names[mode], row, flush=True)
print("REPLAY_DONE")
