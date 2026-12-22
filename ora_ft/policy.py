"""Batched closed-loop inference for fine-tuned Ora checkpoints (LeRobot layout: merged weights or a LoRA adapter).

LeRobot's `OraPolicy` runs one conversation per environment, one after another. Benchmark rollouts of one task run in
lock-step and their prompts have the same length (states are written with three digits per number), so the conversations
are batched here: same tokens, attention rule, positions and sampling, one forward pass for all environments.
Every step acts (no reasoning turn and no end-of-task token), which is what the fine-tuning data contains.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.ora.conversation_ora import mrope_positions
from lerobot.policies.ora.modeling_ora import ADAPTIVE_TEMPERATURE_STEP, OraPolicy
from lerobot.policies.ora.processor_ora import ORA_STEP_TOKENS
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS
from ora_ft import fast_init, spaces  # noqa: F401


def resolve(path: str | Path) -> str:
    """A local folder, or a Hub repository downloaded to one (a LoRA adapter has to be read from disk)."""
    if Path(path).exists():
        return str(path)
    from huggingface_hub import snapshot_download

    return snapshot_download(str(path))


def load_policy(path: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> OraPolicy:
    path = resolve(path)
    config = PreTrainedConfig.from_pretrained(path)
    # loaded on the CPU: a float32 training checkpoint would take twice the GPU memory while it loads
    config.device, config.dtype, config.gradient_checkpointing = "cpu", dtype, False
    if config.action_codec and not Path(config.action_codec).is_dir():  # trained on another machine
        local = Path(os.environ.get("ORA_ROOT", ".")) / "codecs" / Path(config.action_codec).name
        if local.is_dir():
            config.action_codec = str(local)
    adapter = Path(path) / "adapter_config.json"
    if not adapter.exists():
        config.pretrained_path = path
        policy = OraPolicy.from_pretrained(path, config=config)
    else:
        from peft import PeftModel

        base = json.loads(adapter.read_text())["base_model_name_or_path"]
        config.use_peft = False
        config.pretrained_path = base
        policy = OraPolicy.from_pretrained(base, config=config)
        policy = PeftModel.from_pretrained(policy, path).merge_and_unload()
        policy.config.pretrained_path = path
    policy.config.device = device
    return policy.to(device=device).eval()


class OraRunner:
    def __init__(self, path: str | Path, device: str = "cuda", temperature: float | None = None):
        path = resolve(path)
        self.policy, self.device = load_policy(path, device), device
        self.config = self.policy.config
        self.pre, _ = make_pre_post_processors(self.config, pretrained_path=str(path),
                                               preprocessor_overrides={"device_processor": {"device": device}})
        self.cameras = list(self.config.image_features)
        self.native = bool(self.config.pose_action_arms)
        trained = Path(path) / "ora_ft_config.json"
        self.space = json.loads(trained.read_text())["space"] if trained.exists() else "native20" if self.native else "delta7"
        # A checkpoint trained on single steps has never seen a past step: every step opens a new conversation.
        self.markov = self.config.n_history_steps == 1
        self.temperature = self.config.action_temperature if temperature is None else temperature
        self.reset()

    def _absolute(self, chunk: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Chunks (B, T, D) as the benchmark takes them: the codec writes poses and joints relative to the states (B, D)."""
        if self.space == "joint14":
            return spaces.joint_absolute(chunk, state[:, None])
        return spaces.absolute_chunk(chunk, state[:, None].repeat(chunk.shape[1], 1)) if self.native else chunk

    def reset(self) -> None:
        self.cache, self.kept, self.preserved_end, self.opening = None, 0, 0, True
        self.last_codes = self.row_temperature = None

    def _feed(self, tokens: torch.Tensor, tail: list[int], features=(), grids=()) -> torch.Tensor:
        batch, length = tokens.shape
        positions, end = mrope_positions(tokens[0].tolist(), grids, self.preserved_end + tail[1], self.config.token_ids["image_pad"])
        seen = self.kept + tail[0]
        attention = torch.ones(1, 1, length, seen + length, dtype=torch.bool, device=self.device)
        attention[..., seen:] = attention[..., seen:].tril()
        hidden = self.policy._language_model(self.policy._embed(tokens, list(features)), attention.expand(batch, -1, -1, -1), None,
                                             positions[:, None].expand(-1, batch, -1).to(self.device), cache=self.cache)
        tail[0] += length
        tail[1] = end - self.preserved_end
        return self.policy.vlm.lm_head(hidden[:, -1]).float()

    def _sample(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.masked_fill(~self.policy.allowed_tokens[0], float("-inf"))
        if self.temperature == 0:
            return logits.argmax(-1)
        scores, index = logits.topk(self.config.action_top_k, dim=-1)
        choice = torch.multinomial(torch.softmax(scores / self.row_temperature[:, None], dim=-1), 1)
        return index.gather(1, choice)[:, 0]

    @torch.inference_mode()
    def act(self, images: dict[str, np.ndarray], state8: np.ndarray, task: str) -> np.ndarray:
        """Images {camera: (B, H, W, 3) uint8} in the dataset's orientation and LIBERO states (B, 8) -> chunks (B, T, action_dim).

        `native20` policies return absolute target poses; use `spaces.target_to_action` at every control step.
        """
        if self.markov:
            self.reset()
        batch = len(state8)
        state = spaces.native_state(state8) if self.native else state8
        observation = {f"observation.images.{k}": torch.from_numpy(np.ascontiguousarray(v)).permute(0, 3, 1, 2).float() / 255 for k, v in images.items()}
        observation |= {"observation.state": torch.from_numpy(np.asarray(state, dtype=np.float32)), "task": [task] * batch}
        x = self.pre(observation)
        if self.cache is None:
            self.cache = DynamicCache(config=self.policy.vlm.config.text_config)
            self.row_temperature = torch.full((batch,), float(self.temperature), device=self.device)
        prompt = x[OBS_LANGUAGE_TOKENS] if self.opening else x[ORA_STEP_TOKENS]
        features, grids = self.policy._image_features([x[k][b] for b in range(batch) for k in self.cameras])

        tail, codes, ids = [0, 0], [], self.config.token_ids
        logits = self._feed(prompt, tail, features, grids[: len(self.cameras)])
        for i in range(self.policy.action_codec.tokens_per_chunk):
            codes.append(self._sample(logits))
            if i + 1 < self.policy.action_codec.tokens_per_chunk:
                logits = self._feed(codes[-1][:, None], tail)
        ending = torch.tensor([[ids["im_end"], ids["newline"]]], device=self.device).expand(batch, -1)
        self._feed(torch.cat([codes[-1][:, None], ending], dim=1), tail)
        if self.opening:
            self.kept, self.preserved_end, self.opening = self.kept + tail[0], self.preserved_end + tail[1], False
        else:
            for layer in self.policy.full_attention_layers:
                self.cache.layers[layer].crop(-tail[0])

        codes = torch.stack(codes, dim=1)
        if self.config.adaptive_action_temperature and self.temperature > 0:
            repeated = torch.zeros(batch, dtype=torch.bool, device=self.device) if self.last_codes is None else (codes == self.last_codes).all(-1)
            step = torch.where(repeated, ADAPTIVE_TEMPERATURE_STEP, -ADAPTIVE_TEMPERATURE_STEP)
            self.row_temperature = (self.row_temperature + step).clamp(self.temperature, 1.0)
        self.last_codes = codes
        return self._absolute(self.policy.action_codec.decode(codes - ids["first_action"]).float().cpu().numpy(), state)
