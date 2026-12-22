"""The batched runner writes the same action codes as LeRobot's per-environment OraPolicy (greedy), over several steps.

    CUDA_VISIBLE_DEVICES=0 python tests/test_inference_parity.py <checkpoint>
"""

import os
import sys
import time

import numpy as np
import torch

from lerobot.datasets import LeRobotDataset
from ora_ft import spaces
from ora_ft.policy import OraRunner

runner = OraRunner(sys.argv[1], temperature=0.0)
policy, config = runner.policy, runner.config
data = LeRobotDataset("lerobot/libero", root=os.environ["HF_LEROBOT_HOME"] + "/lerobot/libero", video_backend="pyav")
start, batch, steps = int(data.meta.episodes["dataset_from_index"][3]), 3, 6
cams = [c.rsplit(".", 1)[-1] for c in runner.cameras]
config.action_temperature, config.adaptive_action_temperature = 0.0, False
policy.reset()
codes_ref, codes_new, chunks, t_ref, t_new = [], [], [], 0.0, 0.0
for k in range(steps):
    rows = [data[start + 5 * k + 7 * b] for b in range(batch)]  # three windows of one episode, shifted
    state8 = np.stack([r["observation.state"].numpy() for r in rows])
    images = [np.stack([(r[c] * 255).round().byte().permute(1, 2, 0).numpy() for r in rows]) for c in ("observation.images.image", "observation.images.image2")]
    t = time.time()
    chunks.append(runner.act(dict(zip(cams, images, strict=True)), state8, rows[0]["task"]))
    t_new += (time.time() - t) * (k > 0)
    codes_new.append((runner.last_codes - config.token_ids["first_action"]).cpu())
    state = spaces.native_state(state8) if runner.native else state8
    x = runner.pre({f"observation.images.{c}": torch.from_numpy(i).permute(0, 3, 1, 2).float() / 255 for c, i in zip(cams, images, strict=True)}
                   | {"observation.state": torch.from_numpy(state), "task": [rows[0]["task"]] * batch})
    allowed = policy.allowed_tokens.clone()
    policy.allowed_tokens[1] = policy.allowed_tokens[0]  # act at every step, as the runner does
    t = time.time()
    policy.predict_action_chunk(x)
    t_ref += (time.time() - t) * (k > 0)
    policy.allowed_tokens.copy_(allowed)
    codes_ref.append(torch.tensor([s.last_codes for s in policy._sessions]) - config.token_ids["first_action"])
new, ref = torch.stack(codes_new), torch.stack(codes_ref)
print("identical codes:", (new == ref).float().mean().item(), "of", ref.numel())
print("first step", new[0].tolist(), ref[0].tolist())
print(f"policy step for {batch} environments: runner {t_new / (steps - 1):.3f}s, per-environment {t_ref / (steps - 1):.3f}s")
print("chunk", np.round(chunks[-1][0], 3).tolist())
