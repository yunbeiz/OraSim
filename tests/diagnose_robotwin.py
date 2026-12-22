"""Open-loop check of a RoboTwin checkpoint on held-out demonstrations: are the predicted joint targets close to the
demonstrated ones, compared with standing still? Also feeds the images at the simulator's 320x240, as the evaluation does.

    CUDA_VISIBLE_DEVICES=0 python tests/diagnose_robotwin.py <checkpoint> [episodes] [every]
"""

import os
import sys

import numpy as np
from PIL import Image

from lerobot.datasets import LeRobotDataset
from ora_ft import spaces
from ora_ft.engine import OraEngine, Request

engine = OraEngine(sys.argv[1], temperature=0.0, max_batch=8)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
every = int(sys.argv[3]) if len(sys.argv) > 3 else 10
data = LeRobotDataset("lerobot/robotwin_unified", root=os.environ["HF_LEROBOT_HOME"] + "/lerobot/robotwin_unified", video_backend="pyav")
cameras = ("observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist")
held = np.linspace(0, data.meta.total_episodes - 1, 100).round().astype(int)  # the training run's validation episodes
pic = lambda t: (t * 255).round().byte().permute(1, 2, 0).numpy()  # noqa: E731
small = lambda p: np.asarray(Image.fromarray(p).resize((320, 240), Image.BILINEAR))  # noqa: E731
rows = []
for e in held[np.linspace(0, len(held) - 1, n).round().astype(int)]:
    a, b = int(data.meta.episodes["dataset_from_index"][e]), int(data.meta.episodes["dataset_to_index"][e])
    actions = np.stack(data.hf_dataset.with_format("numpy")[a:b]["action"]).astype(np.float32)
    start = len(rows)
    for i in range(a, b - 5, every):
        x = data[i]
        state, truth = x["observation.state"].numpy(), actions[i - a : i - a + 5]
        pictures = [pic(x[c]) for c in cameras]
        out = {}
        for mode, images in (("full", pictures), ("320x240", [small(p) for p in pictures])):
            out[mode] = engine.step([Request(f"{e}", tuple(images), state, x["task"], reset=True)])[0][0]
        hold, joints = np.repeat(state[None], 5, 0), spaces.JOINTS14
        rows.append([np.abs(out["full"][:, joints] - truth[:, joints]).mean(), np.abs(out["320x240"][:, joints] - truth[:, joints]).mean(),
                     np.abs(hold[:, joints] - truth[:, joints]).mean(), np.abs(out["full"][:, ~joints] - truth[:, ~joints]).mean(),
                     np.abs(hold[:, ~joints] - truth[:, ~joints]).mean()])
    print("episode", e, x["task"][:60], b - a, "frames", np.mean(rows[start:], 0).round(4), flush=True)
r = np.mean(rows, 0)
print(f"joint error (rad): model {r[0]:.4f}, model at 320x240 {r[1]:.4f}, standing still {r[2]:.4f}")
print(f"gripper error: model {r[3]:.4f}, standing still {r[4]:.4f}")
