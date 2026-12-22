"""Train an Ora FSQ action codec on a dataset's own actions, with LeRobot's implementation.

    python -m ora_ft.train_codec --data $HF_LEROBOT_HOME/lerobot/libero --out $ORA_ROOT/codecs/libero_delta7
    python -m ora_ft.train_codec --data $HF_LEROBOT_HOME/lerobot/robotwin_unified --space joint14 --out $ORA_ROOT/codecs/robotwin_joint14

`lerobot-train-tokenizer` finds gripper dimensions by name, and lerobot/libero does not name its action dimensions, so
this calls the same training function with an explicit gripper mask. Only episodes' complete chunks are used.
"""

import argparse
import glob
import json
import logging

import numpy as np
import pyarrow.parquet as pq
import torch

from lerobot.policies.ora.action_codec_ora import OraActionCodec, codec_statistics, save_ora_codec, train_ora_codec
from ora_ft import spaces
from ora_ft.logger import RunLogger

NAMES = {"delta7": "x,y,z,rx,ry,rz,gripper", "joint14": ",".join(f"{a}_{n}" for a in ("left", "right") for n in ("j1", "j2", "j3", "j4", "j5", "j6", "gripper"))}


def load_columns(root: str, columns: list[str]) -> dict[str, np.ndarray]:
    parts = {c: [] for c in columns}
    for file in sorted(glob.glob(f"{root}/data/*/*.parquet")):
        table = pq.read_table(file, columns=columns)
        for c in columns:
            col = table[c].to_numpy()
            parts[c].append(np.stack(col) if col.dtype == object else col)
    return {c: np.concatenate(v) for c, v in parts.items()}


def train_ordered(chunks: np.ndarray, config: dict, gripper: np.ndarray, steps: int, batch_size: int, lr: float, seed: int = 0) -> tuple[OraActionCodec, dict]:
    """`train_ora_codec` with nested dropout: half of the time only the first k tokens reach the decoder, for a random k.

    The first token then holds the coarse motion and the later ones refine it, so a policy that writes the tokens in order
    first has to decide what it can see, and a wrong late token costs little.
    """
    torch.manual_seed(seed)
    codec = OraActionCodec(config)
    offset, scale = codec_statistics(chunks, gripper, "zero")
    codec.set_statistics(torch.from_numpy(offset), torch.from_numpy(scale), torch.from_numpy(gripper))
    codec.cuda().train()
    with torch.no_grad():
        warped = codec.compand(codec.normalize(torch.from_numpy(chunks).cuda()))
    optimizer = torch.optim.AdamW(codec.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    g, tokens = torch.Generator("cuda").manual_seed(seed), config["latent_positions"]
    for step in range(steps):
        batch = warped[torch.randint(len(warped), (batch_size,), device="cuda", generator=g)]
        kept = torch.randint(1, tokens, (batch_size,), device="cuda", generator=g)
        kept = torch.where(torch.rand(batch_size, device="cuda", generator=g) < 0.5, tokens, kept)
        with torch.autocast("cuda", torch.bfloat16):
            features, _ = codec.quantizer.quantize(codec.encoder(batch).float())
            features = features * (torch.arange(tokens, device="cuda")[None] < kept[:, None])[..., None]
            rec = codec.bound_output(codec.decoder(features))
        loss = torch.nn.functional.mse_loss(rec.float(), batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            logging.info("ordered codec step %d/%d: mse %.6f", step + 1, steps, loss.item())
    codec.eval().requires_grad_(False)
    sample, metrics = torch.from_numpy(chunks[:: max(1, len(chunks) // 50_000)]).cuda(), {}
    del warped
    with torch.no_grad():
        for k in range(1, tokens + 1):
            total = 0.0
            for part in sample.split(4096):
                features, _ = codec.quantizer.quantize(codec.encoder(codec.compand(codec.normalize(part))))
                cut = features * (torch.arange(tokens, device="cuda") < k)[None, :, None]
                total += (codec.denormalize(codec.uncompand(codec.bound_output(codec.decoder(cut)))) - part).abs().sum().item()
            metrics[f"mean_abs_err_first_{k}_tokens"] = total / sample.numel()
    return codec, metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--space", default="delta7", choices=NAMES)
    p.add_argument("--tokens", type=int, default=5, help="tokens per chunk")
    p.add_argument("--ordered", action="store_true", help="coarse-to-fine tokens (nested dropout)")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--run-dir")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)

    d = load_columns(a.data, ["action", "episode_index"] + (["observation.state"] if a.space == "joint14" else []))
    act, ep = d["action"].astype(np.float32), d["episode_index"]
    starts = np.where(ep[: -(a.chunk - 1)] == ep[a.chunk - 1 :])[0]
    chunks = act[starts[:, None] + np.arange(a.chunk)]
    if a.space == "joint14":
        chunks = spaces.joint_relative(chunks, d["observation.state"][starts][:, None])
    names = NAMES[a.space].split(",")
    gripper = np.array(["gripper" in n for n in names])
    config = dict(action_dim=len(names), chunk_length=a.chunk, width=512, depth=4, decoder_depth=4, heads=8, latent_positions=a.tokens,
                  fsq_groups=1, fsq_levels=[8, 8, 8, 8], clip_value=4.0, mu_law=30.0, motion_offset="zero", action_names=names)
    logging.info("%d chunks of %s", len(chunks), chunks.shape[1:])
    if a.ordered:
        codec, metrics = train_ordered(chunks, config, gripper, a.steps, a.batch_size, a.lr)
    else:
        codec, metrics = train_ora_codec(chunks, config, gripper, motion_offset="zero", steps=a.steps, batch_size=a.batch_size, lr=a.lr,
                                         device="cuda", seed=0)
    save_ora_codec(codec, a.out)

    codec.cuda()
    data = torch.from_numpy(chunks).cuda()
    with torch.no_grad():
        ids = torch.cat([codec.encode(x) for x in data.split(8192)])
        rec = torch.cat([codec.decode(x) for x in ids.split(8192)])
    err = (rec - data).abs()
    pct = lambda x, q: float(np.percentile(x.flatten().cpu().numpy(), q))  # noqa: E731
    metrics |= dict(codes_used=int(ids.unique().numel()), mean_abs_err=err.mean().item())
    some = data[:: max(1, len(data) // 50_000)]
    jitter = torch.randn_like(some) * 0.01 * torch.from_numpy(~gripper).cuda()
    with torch.no_grad():
        same = torch.cat([codec.encode(x) == codec.encode(x + n) for x, n in zip(some.split(4096), jitter.split(4096), strict=True)])
        metrics["same_code_after_noise_0.01"] = [round(x, 2) for x in same.float().mean(0).tolist()]
    if a.space == "delta7":
        pos, rot = (rec - data)[..., :3].norm(dim=-1) * 50, (rec - data)[..., 3:6].norm(dim=-1) * 0.5 * 57.2958
        metrics |= dict(pos_err_mm_p50=pct(pos, 50), pos_err_mm_p90=pct(pos, 90), pos_err_mm_p99=pct(pos, 99), rot_err_deg_p90=pct(rot, 90),
                        gripper_wrong=float(((rec[..., 6] > 0) != (data[..., 6] > 0)).float().mean()))
    else:
        joints, worst = err[..., torch.from_numpy(spaces.JOINTS14).cuda()], err[..., torch.from_numpy(spaces.JOINTS14).cuda()].amax(-1)
        moving = data[:, -1, torch.from_numpy(spaces.JOINTS14).cuda()].abs().amax(-1) > 0.02
        metrics |= {f"joint_err_rad_p{q}": pct(joints, q) for q in (50, 90, 99)} | {f"worst_joint_err_rad_p{q}": pct(worst, q) for q in (50, 90, 99)}
        metrics |= {f"worst_joint_err_rad_moving_p{q}": pct(worst[moving], q) for q in (50, 90, 99)}
        metrics |= {f"gripper_err_p{q}": pct(err[..., [6, 13]], q) for q in (50, 90, 99)}
    logging.info(json.dumps(metrics, indent=1))
    json.dump(metrics, open(f"{a.out}/metrics.json", "w"), indent=1)
    if a.run_dir:
        log = RunLogger(a.run_dir, a.run_dir.rstrip("/").split("/")[-1], vars(a) | config, group="codec", job_type="codec")
        log.summary(metrics)
        log.finish()


if __name__ == "__main__":
    main()
