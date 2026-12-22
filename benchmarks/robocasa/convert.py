#!/usr/bin/env python3
"""Cosmos Policy's RoboCasa demonstrations (`nvidia/RoboCasa-Cosmos-Policy`, `success_only/`: 24 tasks, about 50 human demos each,
replayed, no-ops removed, 224x224) as a LeRobot dataset, the training data of Cosmos-Policy-RoboCasa-Predict2-2B.

    python benchmarks/robocasa/convert.py <RoboCasa-Cosmos-Policy folder> [--workers 24]

Cameras: left and right third-person and the wrist camera, upright as Cosmos Policy stores them (its evaluation flips the
simulator's images the same way). State: Cosmos Policy's 9-D proprio (gripper qpos 2, eef position 3, eef quaternion 4).
Action: the 7 manipulation dims of PandaOmron's 12 (OSC_POSE delta 6, gripper 1); the mobile base is not used.
Every task becomes a dataset of its own, and they are aggregated into `lerobot/robocasa_cosmos` under $HF_LEROBOT_HOME.
"""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

CAMERAS = {"observation.images.left": "robot0_agentview_left_rgb", "observation.images.right": "robot0_agentview_right_rgb",
           "observation.images.wrist": "robot0_eye_in_hand_rgb"}
FPS = 20


def features() -> dict:
    image = {"dtype": "video", "shape": (224, 224, 3), "names": ["height", "width", "channels"]}
    return {**{k: image for k in CAMERAS},
            "observation.state": {"dtype": "float32", "shape": (9,), "names": ["gripper_l", "gripper_r", "x", "y", "z", "qx", "qy", "qz", "qw"]},
            "action": {"dtype": "float32", "shape": (7,), "names": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]}}


def convert(job: tuple[str, str]) -> str:
    from lerobot.datasets import LeRobotDataset

    path, root = job
    shutil.rmtree(root, ignore_errors=True)
    data = LeRobotDataset.create(f"local/{Path(root).name}", FPS, features(), root=root, robot_type="panda_omron", use_videos=True)
    with h5py.File(path, "r") as f:
        demos = sorted(f["data"], key=lambda k: int(k.split("_")[1]))
        for k in demos:
            e = f["data"][k]
            task = e.attrs["task_description"]
            task = task.decode() if isinstance(task, bytes) else str(task)
            images = {c: e["obs"][h][:] for c, h in CAMERAS.items()}
            state, action = e["robot_states"][:].astype(np.float32), e["actions"][:, :7].astype(np.float32)
            for t in range(len(action)):
                data.add_frame({**{c: images[c][t] for c in CAMERAS}, "observation.state": state[t], "action": action[t], "task": task})
            data.save_episode()
    data.finalize()
    return f"{Path(path).parts[-3]}: {len(demos)} episodes"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--repo", default="lerobot/robocasa_cosmos")
    a = p.parse_args()
    files = sorted((a.source / "success_only").glob("kitchen_*/*/*/*.hdf5"))
    assert len(files) == 24, files
    out = Path(os.environ["HF_LEROBOT_HOME"]) / a.repo
    parts = [str(out.parent / f"_part_{f.parts[-3]}") for f in files]
    with ProcessPoolExecutor(a.workers) as pool:
        for line in pool.map(convert, zip(map(str, files), parts)):
            print(line, flush=True)
    from lerobot.datasets.aggregate import aggregate_datasets

    shutil.rmtree(out, ignore_errors=True)
    aggregate_datasets([f"local/{Path(r).name}" for r in parts], a.repo, roots=[Path(r) for r in parts], aggr_root=out)
    for r in parts:
        shutil.rmtree(r)
    print("CONVERTED", out, flush=True)


if __name__ == "__main__":
    main()
