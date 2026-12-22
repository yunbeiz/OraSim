"""`delta7` windows give Ora's preprocessor the same tensors as LeRobot's own dataset and delta timestamps."""

import os
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.datasets import LeRobotDataset
from ora_ft import spaces
from ora_ft.data import OraWindows

root = os.environ["HF_LEROBOT_HOME"] + "/lerobot/libero"
history, offsets = [-15, -10, -5, 0], list(range(-15, 5))
ours = OraWindows("lerobot/libero", root, "delta7", history, offsets)
keys = ["observation.state", *ours.cameras]
theirs = LeRobotDataset("lerobot/libero", root=root, video_backend="pyav", delta_timestamps={k: [h / 10 for h in history] for k in keys} | {"action": [o / 10 for o in offsets]})
ends = np.flatnonzero(np.diff(ours.episode))
for i in [0, 3, 12, 500, int(ends[0]), int(ends[0]) + 1, int(ends[5]) - 2, 100_000, len(ours) - 1]:
    a, b = ours[i], theirs[i]
    for k in [*keys, "action", "action_is_pad", "observation.state_is_pad"]:
        assert torch.equal(a[k], b[k]), (i, k)
    assert a["task"] == b["task"]
print("delta7 windows match LeRobot's")

native = OraWindows("lerobot/libero", root, "native20", history, offsets)
rng = np.random.default_rng(0)
raw = SimpleNamespace(state=ours.state, action=ours.action)
for i in rng.integers(0, len(ours), 200):
    back = spaces.target_to_action(native.action[i].astype(np.float64), raw.state[i].astype(np.float64))
    assert np.abs(back - np.clip(raw.action[i], -1, 1)).max() < 2e-3, (i, back, raw.action[i])
    anchor = native.state[i - i % 5]
    rel = spaces.relative_chunk(native.action[i][None], anchor[None])
    assert np.abs(spaces.absolute_chunk(rel, anchor[None]) - native.action[i][None]).max() < 1e-4
print("native20 targets convert back to LIBERO actions")
