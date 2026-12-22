"""Continuous batching for closed-loop Ora: one model serves many independent episodes of different tasks.

After its opening turn, an episode's context is fixed in the full-attention layers (every later step is evicted) and moves on
only in the recurrent states of the linear-attention layers, and every later prompt has the same length. So each call joins
the episodes' states into one batch, runs the step, and splits the recurrent states again.
"""

import copy
from dataclasses import dataclass

import numpy as np
import torch
from transformers import DynamicCache

from lerobot.policies.ora.conversation_ora import mrope_positions
from lerobot.policies.ora.modeling_ora import ADAPTIVE_TEMPERATURE_STEP
from lerobot.policies.ora.processor_ora import ORA_STEP_TOKENS
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from ora_ft import spaces
from ora_ft.policy import OraRunner


@dataclass
class Request:
    session: str
    images: tuple[np.ndarray, ...]  # (H, W, 3) uint8 each, in the order and orientation of the training data's cameras
    state: np.ndarray
    task: str
    reset: bool = False  # start a new episode
    forced: list[int] | None = None  # write these codes instead of sampling (an episode replayed from another one's record)
    seed: int | None = None  # sample this step from its own generator


@dataclass
class Episode:
    layers: list  # cache layers of batch size 1
    kept: int
    preserved_end: int
    temperature: float
    codes: torch.Tensor | None = None


def _tensors(value, fn):
    """Apply `fn` to every batched tensor inside a cache layer's attribute."""
    if torch.is_tensor(value):
        return fn(value) if value.ndim >= 2 else value
    if isinstance(value, dict):
        return {k: _tensors(v, fn) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_tensors(v, fn) for v in value)
    return value


def _join(values: list, pad: int | None):
    first = values[0]
    if torch.is_tensor(first):
        if first.ndim < 2:
            return first
        if pad is not None:  # keys and values, left-padded to the longest opening turn
            values = [torch.nn.functional.pad(v, (0, 0, pad - v.shape[-2], 0)) for v in values]
        return torch.cat(values, dim=0)
    if isinstance(first, dict):
        return {k: _join([v[k] for v in values], pad) for k in first}
    if isinstance(first, list | tuple):
        return type(first)(_join(list(v), pad) for v in zip(*values, strict=True))
    return first


class OraEngine(OraRunner):
    def __init__(self, path, device: str = "cuda", temperature: float | None = None, max_batch: int = 16, samples: int = 1, adaptive: bool | None = None,
                 medoid: bool = False):
        """`samples` chunks are drawn for every request and averaged; with `medoid` the one closest to the others is taken. `adaptive` (default: the checkpoint's config) raises an
        episode's temperature while it repeats the same codes, so that a robot that stands still gets going again."""
        super().__init__(path, device, temperature)
        self.max_batch, self.samples, self.medoid, self.episodes = max_batch, samples, medoid, {}
        self.adaptive = self.config.adaptive_action_temperature if adaptive is None else adaptive
        self.last = {}  # without history: the temperature and the codes of every session's last step
        self.full = set(self.policy.full_attention_layers)

    def end(self, session: str) -> None:
        self.episodes.pop(session, None)
        self.last.pop(session, None)

    def step(self, requests: list[Request]) -> list[tuple[np.ndarray, list[int]]]:
        """One policy step for each request: its action chunk (as `OraRunner.act`) and the codes it wrote."""
        results: dict[int, tuple] = {}
        for r in requests:
            if r.reset:
                self.end(r.session)
        x = self._prepare(requests)
        groups = [([i for i, r in enumerate(requests) if (r.session not in self.episodes) == opening], opening) for opening in (True, False)]
        for group, opening in groups:
            for s in range(0, len(group), self.max_batch):
                part = group[s : s + self.max_batch]
                results.update(zip(part, self._advance([requests[i] for i in part], part, x, opening), strict=True))
        return [results[i] for i in range(len(requests))]

    def _prepare(self, requests: list[Request]) -> dict:
        state = np.stack([r.state for r in requests]).astype(np.float32)
        self._state = spaces.native_state(state) if self.native else state
        pictures = [np.stack(p) for p in zip(*(r.images for r in requests), strict=True)]
        # a checkpoint with more cameras than the benchmark has (Ora's release on a single arm): the missing ones are black
        pictures += [np.zeros_like(pictures[-1])] * (len(self.cameras) - len(pictures))
        observation = {c: torch.from_numpy(p).permute(0, 3, 1, 2).float() / 255 for c, p in zip(self.cameras, pictures, strict=True)}
        return self.pre(observation | {"observation.state": torch.from_numpy(np.asarray(self._state, dtype=np.float32)), "task": [r.task for r in requests]})

    @torch.inference_mode()
    def _advance(self, requests: list[Request], rows: list[int], x: dict, opening: bool):
        config, device, ids = self.config, self.device, self.config.token_ids
        batch = len(requests)
        if opening:
            # opening turns hold the task, so their lengths differ: pad them on the left
            prompts = [x[OBS_LANGUAGE_TOKENS][i][x[OBS_LANGUAGE_ATTENTION_MASK][i].bool()] for i in rows]
            pads = [max(map(len, prompts)) - len(q) for q in prompts]
            prompt = torch.stack([torch.nn.functional.pad(q, (n, 0), value=ids["pad"]) for q, n in zip(prompts, pads, strict=True)])
            cache, kept, ends = DynamicCache(config=self.policy.vlm.config.text_config), [0] * batch, [0] * batch
            temperature = torch.tensor([self.last[r.session][0] if r.session in self.last else float(self.temperature) for r in requests], device=device)
        else:
            episodes, pads = [self.episodes[r.session] for r in requests], [0] * batch
            prompt, kept, ends = x[ORA_STEP_TOKENS][rows], [e.kept for e in episodes], [e.preserved_end for e in episodes]
            cache = DynamicCache(config=self.policy.vlm.config.text_config)
            for index in range(len(cache.layers)):
                layer = copy.copy(episodes[0].layers[index])
                pad = max(kept) if index in self.full else None
                layer.__dict__ = {k: _join([e.layers[index].__dict__[k] for e in episodes], pad) for k in layer.__dict__}
                cache.layers[index] = layer
            temperature = torch.tensor([e.temperature for e in episodes], device=device)
        width = max(kept)
        visible = torch.arange(width, device=device)[None] >= width - torch.tensor(kept, device=device)[:, None]  # (B, width): not padding
        features, grids = self.policy._image_features([x[c][i] for i in rows for c in self.cameras])
        grids, seen, moved = grids[: len(self.cameras)], 0, [0] * batch
        padded = torch.tensor(pads, device=device)

        def feed(tokens, features=(), grids=()):
            nonlocal seen, moved
            length, skip = tokens.shape[1], pads if seen == 0 else [0] * batch
            placed = [mrope_positions(tokens[b, skip[b] :].tolist(), grids, ends[b] + moved[b], ids["image_pad"]) for b in range(batch)]
            positions = torch.stack([torch.nn.functional.pad(q, (n, 0)) for (q, _), n in zip(placed, skip, strict=True)], dim=1).to(device)
            own = torch.ones(length, seen + length, dtype=torch.bool, device=device)
            own[:, seen:] = own[:, seen:].tril()
            own = own[None] & (torch.arange(seen + length, device=device) >= padded[:, None])[:, None]
            linear = None
            if seen == 0 and max(pads):
                own = own | torch.eye(length, dtype=torch.bool, device=device)[None]  # a padding token sees itself, nothing sees it
                linear = torch.arange(length, device=device)[None] >= padded[:, None]
            attention = torch.cat([visible[:, None].expand(-1, length, -1), own.expand(batch, -1, -1)], dim=-1)[:, None]
            embeddings = self.policy._embed(tokens, list(features))
            hidden = self.policy._language_model(embeddings, attention, None if linear is None else linear.to(embeddings.dtype), positions, cache=cache)
            seen += length
            moved = [end - ends[b] for b, (_, end) in enumerate(placed)]
            return self.policy.vlm.lm_head(hidden[:, -1]).float()

        generators = [None if r.seed is None else torch.Generator(device).manual_seed(r.seed) for r in requests]
        codes, logits, k = [], feed(prompt, features, grids), self.samples
        if k > 1:  # several continuations of every prompt
            if not self.markov or any(r.forced for r in requests):
                raise ValueError("averaging samples needs a policy without history")
            for layer in cache.layers:
                layer.__dict__ = {n: _tensors(v, lambda t: t.repeat_interleave(k, 0)) for n, v in layer.__dict__.items()}
            logits, temperature, visible, padded = (t.repeat_interleave(k, 0) for t in (logits, temperature, visible, padded))
            batch, ends, moved, generators = batch * k, [e for e in ends for _ in range(k)], [m for m in moved for _ in range(k)], [g for g in generators for _ in range(k)]
        for position in range(self.policy.action_codec.tokens_per_chunk):
            logits = logits.masked_fill(~self.policy.allowed_tokens[0], float("-inf"))
            if self.temperature == 0:
                token = logits.argmax(-1)
            else:
                scores, index = logits.topk(config.action_top_k, dim=-1)
                p = torch.softmax(scores / temperature[:, None], dim=-1)
                token = torch.stack([index[b, torch.multinomial(p[b], 1, generator=generators[b])[0]] for b in range(batch)])
            for b, r in enumerate(requests):
                if r.forced is not None:
                    token[b] = r.forced[position] + ids["first_action"]
            codes.append(token)
            if position + 1 < self.policy.action_codec.tokens_per_chunk:
                logits = feed(token[:, None])
        if not self.markov:  # close the turn, for the next one to follow
            feed(torch.cat([codes[-1][:, None], torch.tensor([[ids["im_end"], ids["newline"]]], device=device).expand(batch, -1)], dim=1))
        codes = torch.stack(codes, dim=1)

        for b, r in enumerate(requests if not self.markov else []):
            old = self.episodes.get(r.session)
            layers = []
            for index, layer in enumerate(cache.layers):
                if index in self.full and not opening:
                    layers.append(old.layers[index])  # the opening turn only: this step is evicted
                    continue
                single, cut = copy.copy(layer), pads[b] if index in self.full else 0
                single.__dict__ = {k: _tensors(v, lambda t, b=b, cut=cut: (t[b : b + 1, :, cut:] if cut else t[b : b + 1]).clone()) for k, v in layer.__dict__.items()}
                layers.append(single)
            t = float(temperature[b])
            if self.adaptive and self.temperature > 0:
                repeated = old is not None and old.codes is not None and torch.equal(old.codes, codes[b])
                t = min(max(t + (ADAPTIVE_TEMPERATURE_STEP if repeated else -ADAPTIVE_TEMPERATURE_STEP), self.temperature), 1.0)
            self.episodes[r.session] = Episode(layers, seen - pads[b] if opening else old.kept, moved[b] if opening else old.preserved_end, t, codes[b])
        if self.markov and self.adaptive and self.temperature > 0:
            for b, r in enumerate(requests):
                t, old = float(temperature[b * k]), self.last.get(r.session)
                repeated = old is not None and torch.equal(old[1], codes[b * k])
                self.last[r.session] = (min(max(t + (ADAPTIVE_TEMPERATURE_STEP if repeated else -ADAPTIVE_TEMPERATURE_STEP), self.temperature), 1.0), codes[b * k])
        chunks = self.policy.action_codec.decode(codes - ids["first_action"]).float().cpu().numpy()
        chunks, codes = chunks.reshape(-1, k, *chunks.shape[1:]), codes[::k]
        if self.medoid:
            distance = np.sqrt(((chunks[:, :, None] - chunks[:, None]) ** 2).sum((-1, -2))).sum(-1)  # (B, k)
            chunks = chunks[np.arange(len(chunks)), distance.argmin(1)]
        else:
            chunks = chunks.mean(1)
        chunks = self._absolute(chunks, self._state[rows])
        return list(zip(chunks, (codes - ids["first_action"]).tolist(), strict=True))
