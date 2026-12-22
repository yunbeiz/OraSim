"""Fine-tune Ora on a benchmark: DDP + LoRA, or a full fine-tune sharded with FSDP2.

    torchrun --standalone --nproc-per-node=8 -m ora_ft.train benchmarks/libero/configs/lora_native20.yaml [key=value ...]

The model, its conversation layout, attention rule and loss are LeRobot's (`lerobot.policies.ora`); this file is the
training loop around them. Checkpoints use LeRobot's layout, so `lerobot-eval` and `ora_ft.eval_libero` both load them.
A run continues from its last checkpoint when it is started again with the same name.
"""

import json
import math
import os
import random
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Sampler

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.ora.configuration_ora import OraConfig
from lerobot.policies.ora.modeling_ora import OraPolicy
from ora_ft import fast_init  # noqa: F401
from ora_ft.data import OraWindows, augment
from ora_ft.logger import RunLogger

DEFAULTS = dict(
    name=None, repo_id="lerobot/libero", data_root="${HF_LEROBOT_HOME}/lerobot/libero", base="lerobot/ora", space="native20", codec=None,
    mode="lora", lora_r=32, lora_alpha=32, batch_size=16, accum=1, steps=20000, lr=5e-5, lr_end=5e-6, warmup=500, schedule_steps=0, decay_from=0, weight_decay=0.0, clip=1.0,
    image_max_pixels=None, n_history_steps=4, action_start_offset=0, history_mask_prob=0.1, augment=False, action_noise=0.0, state_noise=0.0, chunk=5, seed=1000, workers=6, log_every=10, save_every=2000,
    keep_last=3, keep_every=0, val_episodes=0, val_every=1000, tags=[],
)


def load_config(argv: list[str]) -> dict:
    cfg = DEFAULTS | yaml.safe_load(open(argv[0]))
    for arg in argv[1:]:
        key, value = arg.split("=", 1)
        if key not in cfg:
            raise SystemExit(f"unknown option {key}")
        cfg[key] = yaml.safe_load(value)
        if isinstance(DEFAULTS.get(key), float):
            cfg[key] = float(cfg[key])
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"unknown options {unknown}")
    cfg["name"] = cfg["name"] or Path(argv[0]).stem
    return {k: os.path.expandvars(v) if isinstance(v, str) else v for k, v in cfg.items()}


class ResumableSampler(Sampler):
    """Every rank's share of a fresh permutation per epoch; starts at any global sample count."""

    def __init__(self, n: int, rank: int, world: int, seed: int, start: int = 0):
        self.n, self.rank, self.world, self.seed, self.start = n // world * world, rank, world, seed, start

    def __iter__(self):
        epoch, skip = divmod(self.start, self.n)
        while True:
            order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + epoch))
            yield from order[skip + self.rank :: self.world].tolist()
            epoch, skip = epoch + 1, 0


def build(cfg: dict, data: OraWindows, device: torch.device):
    shape = lambda key: (3, *data.meta.features[key]["shape"][:2])  # noqa: E731  (H, W, C) in the dataset
    features = {data.camera_name(c): PolicyFeature(FeatureType.VISUAL, shape(c)) for c in data.cameras}
    features["observation.state"] = PolicyFeature(FeatureType.STATE, (data.state.shape[-1],))
    native = cfg["space"] == "native20"
    base = OraConfig.from_pretrained(cfg["base"])
    config = OraConfig(
        input_features=features, output_features={"action": PolicyFeature(FeatureType.ACTION, (data.action.shape[-1],))}, device=device.type,
        action_codec=None if native else cfg["codec"], action_codec_config=base.action_codec_config if native else None,
        token_ids=base.token_ids, vlm_config=base.vlm_config, use_relative_actions=native, pose_action_arms=[0, 10] if native else [],
        chunk_size=cfg["chunk"], n_action_steps=cfg["chunk"], action_start_offset=cfg["action_start_offset"], n_history_steps=cfg["n_history_steps"], action_history_mask_prob=cfg["history_mask_prob"],
        image_max_pixels=cfg["image_max_pixels"] or base.image_max_pixels, opening_reasoning=False, gradient_checkpointing=True, push_to_hub=False,
        dtype=torch.bfloat16 if cfg["mode"] == "lora" else torch.float32,
    )
    config.pretrained_path = cfg["base"]
    policy = OraPolicy.from_pretrained(cfg["base"], config=config)
    pre, post = make_pre_post_processors(config, dataset_stats={k: {s: torch.from_numpy(v) for s, v in d.items()} for k, d in data.stats().items()})
    return policy, pre, post


def lr_at(step: int, cfg: dict) -> float:
    """Linear warmup, then a cosine over `schedule_steps` (default: `steps`). With `decay_from`, the rate falls linearly from its
    value there to `lr_end` at `steps` (a cool-down that ends a run early, as in warmup-stable-decay schedules)."""
    if cfg["decay_from"] and step >= cfg["decay_from"]:
        start = lr_at(cfg["decay_from"], cfg | dict(decay_from=0))
        return cfg["lr_end"] + (start - cfg["lr_end"]) * max(0.0, cfg["steps"] - step) / max(1, cfg["steps"] - cfg["decay_from"])
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    total = cfg["schedule_steps"] or cfg["steps"]
    t = min(1.0, (step - cfg["warmup"]) / max(1, total - cfg["warmup"]))
    return cfg["lr_end"] + 0.5 * (cfg["lr"] - cfg["lr_end"]) * (1 + math.cos(math.pi * t))


def local_shards(policy, optimizer) -> dict:
    """This rank's part of the float32 weights and of AdamW's state, by parameter name."""
    params = {n: p for n, p in policy.named_parameters() if p.requires_grad}
    return dict(weights={n: p.to_local().detach().cpu() for n, p in params.items()},
                optimizer={n: {k: (v.to_local() if hasattr(v, "to_local") else v).cpu() for k, v in optimizer.state[p].items()} for n, p in params.items()})


def restore_shards(policy, optimizer, state: dict) -> None:
    if state["world"] != dist.get_world_size():
        raise RuntimeError(f"a sharded run continues on the same number of GPUs ({state['world']})")
    with torch.no_grad():
        for n, p in policy.named_parameters():
            if not p.requires_grad:
                continue
            p.to_local().copy_(state["weights"][n])
            slot = {}
            for k, v in state["optimizer"][n].items():
                if k == "step":
                    slot[k] = v.to(p.device)
                else:
                    slot[k] = torch.zeros_like(p)
                    slot[k].to_local().copy_(v)
            optimizer.state[p] = slot


def main() -> None:
    cfg = load_config(sys.argv[1:])
    dist.init_process_group("nccl")
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    main_rank, full = rank == 0, cfg["mode"] == "full"
    run = Path(os.environ["ORA_ROOT"]) / "runs" / cfg["name"]
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)

    chunk = cfg["chunk"]
    history = [-chunk * k for k in reversed(range(cfg["n_history_steps"]))]
    offsets = list(range(history[0] + cfg["action_start_offset"], cfg["action_start_offset"] + chunk))
    data = OraWindows(cfg["repo_id"], cfg["data_root"], cfg["space"], history, offsets)
    val_index = None
    if cfg["val_episodes"]:  # held out evenly over the dataset
        held = np.linspace(0, data.meta.total_episodes - 1, cfg["val_episodes"]).round().astype(int).tolist()
        keep = [e for e in range(data.meta.total_episodes) if e not in set(held)]
        data.frames = np.flatnonzero(np.isin(data.episode, keep))
        val_frames = np.flatnonzero(np.isin(data.episode, held))
        n_val = cfg["batch_size"] * world * 4  # whole batches, the same number on every rank
        val_index = val_frames[np.linspace(0, len(val_frames) - 1, n_val).round().astype(int)][rank::world]

    if cfg["action_noise"] or cfg["state_noise"]:
        if cfg["space"] == "native20":
            raise SystemExit("noise on poses with 6-D rotations is not implemented")
        data.set_noise(cfg["action_noise"], cfg["state_noise"])

    last = run / "checkpoints" / "last"
    resume = last.resolve() if last.exists() else None
    policy, pre, post = build(cfg, data, device)
    if full:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh("cuda", (world,))
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, cast_forward_inputs=False)
        for module in list(policy.modules()):
            if type(module).__name__ in ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"):
                fully_shard(module, mesh=mesh, mp_policy=mp)
        # the frozen codec stays whole and in float32
        fully_shard(policy, mesh=mesh, mp_policy=mp, ignored_params=set(policy.action_codec.parameters()))
        model = policy.to(device)
    else:
        if resume:
            from peft import PeftModel

            policy = PeftModel.from_pretrained(policy, str(resume / "pretrained_model"), is_trainable=True)
        else:
            policy = policy.wrap_with_peft(peft_cli_overrides=dict(method_type="LORA", r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"]))
        policy = policy.to(device)
        model = torch.nn.parallel.DistributedDataParallel(policy, device_ids=[local], gradient_as_bucket_view=True)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8, weight_decay=cfg["weight_decay"], fused=True)

    step = 0
    if resume:
        state = torch.load(resume / "training_state" / ("state.pt" if not full else f"state_{rank}.pt"), map_location="cpu", weights_only=True)
        step = state["step"]
        if full:
            restore_shards(policy, optimizer, state)
        else:
            optimizer.load_state_dict(state["optimizer"])
    torch.manual_seed(cfg["seed"] * 1000 + rank + step)
    random.seed(cfg["seed"] + rank + step)
    per_update = cfg["batch_size"] * world * cfg["accum"]
    sampler = ResumableSampler(len(data), rank, world, cfg["seed"], start=step * per_update)
    loader = iter(DataLoader(data, batch_size=cfg["batch_size"], sampler=sampler, num_workers=cfg["workers"], pin_memory=True, persistent_workers=True,
                             prefetch_factor=4, drop_last=True, multiprocessing_context="fork"))
    cameras = [data.camera_name(c) for c in data.cameras]
    wrist = {c for c in cameras if "wrist" in c or c.endswith("image2")}
    log = None
    if main_rank:
        n = sum(p.numel() for p in params)
        print(f"{cfg['name']}: {n / 1e6:.0f}M trainable, {len(data)} windows, {per_update} per update, from step {step}", flush=True)
        log = RunLogger(run, cfg["name"], cfg | dict(world=world, global_batch=per_update, trainable=n), group="train",
                        tags=["ora_ft-trainer", cfg["mode"], cfg["space"], *cfg["tags"]])

    def forward(batch: dict):
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        if cfg["augment"] and model.training:
            augment(batch, cameras, wrist)
        with torch.autocast("cuda", torch.bfloat16):
            return model(pre(batch))

    def save(step: int) -> None:
        folder = run / "checkpoints" / f"{step:06d}"
        tmp = run / "checkpoints" / f".tmp_{step:06d}"
        pretrained, training = tmp / "pretrained_model", tmp / "training_state"
        if main_rank:
            shutil.rmtree(tmp, ignore_errors=True)
            pretrained.mkdir(parents=True), training.mkdir()
        dist.barrier()
        if full:
            weights = get_model_state_dict(policy, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            torch.save(dict(step=step, world=world, **local_shards(policy, optimizer)), training / f"state_{rank}.pt")
            if main_rank:
                from safetensors.torch import save_file

                # bf16 for inference, as Ora's release (the codec in float32); the float32 master weights are in training_state
                weights = {k: (v if k.startswith("action_codec.") or not v.is_floating_point() else v.to(torch.bfloat16)).contiguous() for k, v in weights.items()}
                save_file(weights, str(pretrained / "model.safetensors"), metadata={"format": "pt"})
        elif main_rank:
            policy.save_pretrained(str(pretrained))
            torch.save(dict(step=step, optimizer=optimizer.state_dict()), training / "state.pt")
        if main_rank:
            (policy if full else policy.get_base_model()).config._save_pretrained(pretrained)
            pre.save_pretrained(pretrained), post.save_pretrained(pretrained)
            (pretrained / "ora_ft_config.json").write_text(json.dumps(cfg, indent=1))
        dist.barrier()
        if main_rank:
            shutil.rmtree(folder, ignore_errors=True)
            tmp.rename(folder)
            link = run / "checkpoints" / ".last"
            link.unlink(missing_ok=True)
            link.symlink_to(folder.name)
            link.rename(last)
            saved = sorted(p for p in (run / "checkpoints").glob("[0-9]*") if p.is_dir())
            for old in saved[: -cfg["keep_last"]]:  # only the newest checkpoints can be continued
                shutil.rmtree(old / "training_state", ignore_errors=True)
                if cfg["keep_every"] and int(old.name) % cfg["keep_every"] and any(run.glob(f"eval*/{old.name}/DONE")):
                    shutil.rmtree(old)  # evaluated, and not one of the kept steps
            print(f"saved {folder}", flush=True)
        dist.barrier()

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        total, frames, noise = torch.zeros(2, device=device), data.frames, (data.action_noise, data.state_noise)
        data.action_noise = data.state_noise = 0.0
        data.frames = np.arange(len(data.episode))
        for s in range(0, len(val_index), cfg["batch_size"]):
            rows = [data[int(i)] for i in val_index[s : s + cfg["batch_size"]]]
            loss, _ = forward(torch.utils.data.default_collate(rows))
            total += torch.tensor([loss.item(), 1.0], device=device)
        data.frames, (data.action_noise, data.state_noise) = frames, noise
        dist.all_reduce(total)
        model.train()
        return (total[0] / total[1]).item()

    model.train()
    window, t0, waited = [], time.time(), 0.0
    while step < cfg["steps"]:
        for g in optimizer.param_groups:
            g["lr"] = lr_at(step, cfg)
        for micro in range(cfg["accum"]):
            t1 = time.time()
            batch = next(loader)
            waited += time.time() - t1
            sync = nullcontext() if full or micro == cfg["accum"] - 1 else model.no_sync()
            with sync:
                loss, metrics = forward(batch)
                (loss / cfg["accum"]).backward()
            window.append([metrics["loss"], metrics.get("action_loss", 0.0), metrics.get("action_accuracy", 0.0)])
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite gradient norm at step {step}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % cfg["log_every"] == 0:
            mean = torch.tensor(np.mean(window, axis=0), device=device, dtype=torch.float32)
            dist.all_reduce(mean)
            mean = (mean / world).tolist()
            if main_rank:
                dt = (time.time() - t0) / cfg["log_every"]
                row = {"train/loss": mean[0], "train/action_loss": mean[1], "train/action_accuracy": mean[2], "train/grad_norm": float(norm),
                       "train/lr": optimizer.param_groups[0]["lr"], "train/step_s": dt, "train/data_s": waited / cfg["log_every"], "train/samples_per_s": per_update / dt,
                       "train/samples": step * per_update, "train/epochs": step * per_update / len(data), "train/gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
                log.log(row, step)
                print(f"step {step} loss {mean[0]:.3f} action {mean[1]:.3f} acc {mean[2]:.3f} grad {float(norm):.2f} lr {row['train/lr']:.1e} {dt:.2f}s/step data {row['train/data_s']:.2f}s "
                      f"{row['train/samples_per_s']:.1f} smp/s mem {row['train/gpu_mem_gb']:.1f}GB", flush=True)
            window, t0, waited = [], time.time(), 0.0
        if val_index is not None and step % cfg["val_every"] == 0:
            v = validate()
            if main_rank:
                log.log({"val/loss": v}, step)
                print(f"step {step} val_loss {v:.3f}", flush=True)
            t0 = time.time()
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            save(step)
            t0 = time.time()
    if main_rank:
        log.finish()
        print("TRAINING_DONE", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
