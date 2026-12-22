"""Open-loop check of a checkpoint on the training data's observations: does it predict the demonstrated actions, and does a
long conversation (as in a rollout) predict as well as the short windows it was trained on?

    CUDA_VISIBLE_DEVICES=0 python tests/diagnose_openloop.py <checkpoint> [episodes]

stream:  one conversation from the episode's start, fed the demonstrated action codes (rollouts, without their own errors)
window:  a new conversation over the last 4 steps, exactly a training window
single:  the current observation alone
"""

import os
import sys
from collections import defaultdict

import numpy as np
import torch

from lerobot.datasets import LeRobotDataset
from ora_ft.engine import OraEngine, Request

engine = OraEngine(sys.argv[1], temperature=0.0, max_batch=8)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
data = LeRobotDataset("lerobot/libero", root=os.environ["HF_LEROBOT_HOME"] + "/lerobot/libero", video_backend="pyav")
codec = engine.policy.action_codec
pic = lambda t: (t * 255).round().byte().permute(1, 2, 0).numpy()  # noqa: E731
error, hits, gripper = defaultdict(list), defaultdict(list), defaultdict(list)
for e in np.linspace(5, data.meta.total_episodes - 5, n).round().astype(int):
    a, b = int(data.meta.episodes["dataset_from_index"][e]), int(data.meta.episodes["dataset_to_index"][e])
    frames = [data[i] for i in range(a, b - 5, 5)]
    truth = np.stack([np.stack([data.hf_dataset[j]["action"].numpy() for j in range(i, i + 5)]) for i in range(a, b - 5, 5)])
    with torch.no_grad():
        codes = codec.encode(torch.from_numpy(truth).to(engine.device)).tolist()
    rq = lambda s, k, reset, forced: Request(s, (pic(frames[k]["observation.images.image"]), pic(frames[k]["observation.images.image2"])), frames[k]["observation.state"].numpy(),  # noqa: E731
                                            frames[k]["task"], reset=reset, forced=forced)
    for k in range(len(frames)):
        engine.step([rq("probe", k, True, None)]) if False else None
        # the prediction at k, then the same step written with the demonstrated codes
        saved = engine.episodes.get("stream")
        out = {"stream": engine.step([rq("stream", k, k == 0, None)])[0]}
        if saved is not None:
            engine.episodes["stream"] = saved
        engine.step([rq("stream", k, k == 0, codes[k])])
        first = max(0, k - 3)
        for j in range(first, k):
            engine.step([rq("window", j, j == first, codes[j])])
        out["window"] = engine.step([rq("window", k, k == first, None)])[0]
        out["single"] = engine.step([rq("single", k, True, None)])[0]
        for mode, (chunk, code) in out.items():
            part = min(int(4 * k / len(frames)), 3)
            error[mode, part].append(np.abs(chunk[:, :6] - truth[k][:, :6]).mean())
            gripper[mode, part].append(((chunk[:, 6] > 0) == (truth[k][:, 6] > 0)).mean())
            hits[mode, part].append(np.mean(np.array(code) == np.array(codes[k])))
    print("episode", e, len(frames), "steps", flush=True)
actions = np.stack([x.numpy() for x in data.hf_dataset[:20000]["action"]]) if False else np.stack(data.hf_dataset.with_format("numpy")["action"][:50000])
print("mean absolute error of always predicting the mean action:", np.abs(actions[:, :6] - actions[:, :6].mean(0)).mean().round(4))
print("quarter of the episode:   1       2       3       4")
for name, table in (("action error", error), ("gripper correct", gripper), ("token accuracy", hits)):
    for mode in ("stream", "window", "single"):
        print(f"{name:16s} {mode:7s}", "  ".join(f"{np.mean(table[mode, q]):.4f}" for q in range(4)))
