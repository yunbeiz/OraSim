"""Does left-padding opening turns change the logits by more than ordinary batching does?

    CUDA_VISIBLE_DEVICES=0 python tests/test_engine_padding.py <checkpoint>

Each of 8 episodes' first steps is run alone, as 8 copies in a batch (no padding), and in one padded batch, with the same
codes written every time. The second and third differ from the first only by bfloat16 rounding if the padding is right.
"""

import os
import sys

import torch

from lerobot.datasets import LeRobotDataset
from ora_ft.engine import OraEngine, Request

engine = OraEngine(sys.argv[1], temperature=0.0)
data = LeRobotDataset("lerobot/libero", root=os.environ["HF_LEROBOT_HOME"] + "/lerobot/libero", video_backend="pyav")
pic = lambda t: (t * 255).round().byte().permute(1, 2, 0).numpy()  # noqa: E731
rows = [data[int(data.meta.episodes["dataset_from_index"][e]) + 40] for e in (0, 400, 800, 1200, 1600, 30, 700, 1100)]
seen = []
engine.policy.vlm.lm_head.register_forward_hook(lambda m, i, o: seen.append(o.float()))


def run(indices, forced=None):
    seen.clear()
    out = engine.step([Request(str(k), (pic(rows[b]["observation.images.image"]), pic(rows[b]["observation.images.image2"])), rows[b]["observation.state"].numpy(),
                               rows[b]["task"], reset=True, forced=None if forced is None else forced[b]) for k, b in enumerate(indices)])
    allowed = engine.policy.allowed_tokens[0]
    return [codes for _, codes in out], torch.stack(seen[:5], dim=1)[..., allowed].cpu()  # (B, 5, codes)


alone = [run([b]) for b in range(8)]
codes, single = [c[0] for c, _ in alone], torch.cat([x for _, x in alone])
copies = torch.cat([run([b] * 8, codes)[1][:1] for b in range(8)])
_, padded = run(range(8), codes)
margin = single.topk(2, dim=-1).values
margin = margin[..., 0] - margin[..., 1]
for name, x in (("8 copies", copies), ("padded", padded)):
    error = (x - single).abs()
    print(f"{name:9s} mean |logit difference| {error.mean():.4f}  max {error.max():.3f}  same best code {(x.argmax(-1) == single.argmax(-1)).float().mean():.3f}"
          f"  per episode {[round(e, 4) for e in error.mean((1, 2)).tolist()]}")
print("margin between the best two codes: median", round(margin.median().item(), 3), "where padded differs", margin[padded.argmax(-1) != single.argmax(-1)].tolist())
