"""The engine, with episodes of different tasks joined in one batch, writes the codes the runner writes for each alone (greedy).

    CUDA_VISIBLE_DEVICES=0 python tests/test_engine_parity.py <checkpoint>
"""

import os
import sys
import time

import numpy as np
import torch

from lerobot.datasets import LeRobotDataset
from ora_ft.engine import OraEngine, Request

engine = OraEngine(sys.argv[1], temperature=0.0)
data = LeRobotDataset("lerobot/libero", root=os.environ["HF_LEROBOT_HOME"] + "/lerobot/libero", video_backend="pyav")
starts = [int(data.meta.episodes["dataset_from_index"][e]) for e in (0, 400, 800, 1200, 1600, 30, 700, 1100)]
steps = 8
pic = lambda t: (t * 255).round().byte().permute(1, 2, 0).numpy()  # noqa: E731
rows = [[data[s + 5 * k] for k in range(steps)] for s in starts]
print("tasks:", len({r[0]["task"] for r in rows}))
alone = []
for r in rows:
    engine.reset()
    out = []
    for x in r:
        engine.act({c.rsplit(".", 1)[-1]: pic(x[k])[None] for c, k in zip(engine.cameras, ("observation.images.image", "observation.images.image2"), strict=True)},
                   x["observation.state"].numpy()[None], x["task"])
        out.append((engine.last_codes[0] - engine.config.token_ids["first_action"]).tolist())
    alone.append(out)
joint, t = [[] for _ in rows], []
for k in range(steps):
    requests = [Request(str(b), (pic(r[k]["observation.images.image"]), pic(r[k]["observation.images.image2"])), r[k]["observation.state"].numpy(), r[k]["task"], reset=k == 0,
                        forced=alone[b][k]) for b, r in enumerate(rows)]
    free = k == steps - 1  # the same history everywhere, then one free step
    if free:
        for q in requests:
            q.forced = None
    t0 = time.time()
    answers = engine.step(requests)
    torch.cuda.synchronize()
    t.append(time.time() - t0)
    for b, (_, codes) in enumerate(answers):
        joint[b].append(codes)
last = np.array([j[-1] for j in joint]) == np.array([a[-1] for a in alone])
print("identical codes after the same history:", last.mean(), "first tokens:", last[:, 0].mean())
print("seconds per joined step of", len(rows), ":", np.round(t, 2).tolist())
