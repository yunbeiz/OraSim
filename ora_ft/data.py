"""Training windows of a LeRobot dataset in either action space.

A sample is `n_history_steps` policy steps, `chunk_size` frames apart, ending at the sampled frame, as LeRobot's Ora
policy trains on. States and actions are kept in memory; only the window's camera frames are decoded. In `delta7` a
sample equals what `lerobot-train` gives the policy; `native20` writes it in Ora's released layout, and `joint14` writes
joint targets relative to the state of their step.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from lerobot.datasets import LeRobotDataset
from ora_ft import spaces

# The released checkpoint's camera names, for the space that keeps its contract.
NATIVE_CAMERAS = {"observation.images.image": "observation.images.base_0_rgb", "observation.images.image2": "observation.images.left_wrist_0_rgb",
                  "observation.images.cam_high": "observation.images.base_0_rgb", "observation.images.cam_left_wrist": "observation.images.left_wrist_0_rgb",
                  "observation.images.cam_right_wrist": "observation.images.right_wrist_0_rgb"}


class OraWindows(Dataset):
    def __init__(self, repo_id: str, root: str, space: str, history: list[int], action_offsets: list[int], episodes: list[int] | None = None,
                 video_backend: str = "pyav"):
        meta_probe = LeRobotDataset(repo_id, root=root, video_backend=video_backend)
        self.cameras, fps = list(meta_probe.meta.camera_keys), meta_probe.fps
        self.data = LeRobotDataset(repo_id, root=root, video_backend=video_backend,
                                   delta_timestamps={c: [h / fps for h in history] for c in self.cameras})
        self.meta, self.space = self.data.meta, space
        hf = self.data.hf_dataset.with_format("numpy")
        state, action = np.stack(hf["observation.state"][:]).astype(np.float32), np.stack(hf["action"][:]).astype(np.float32)
        self.episode = np.asarray(hf["episode_index"][:])
        edges = np.flatnonzero(np.diff(self.episode, prepend=self.episode[0] - 1))
        self.first = np.repeat(edges, np.diff(np.append(edges, len(self.episode))))
        self.last = np.repeat(np.append(edges[1:], len(self.episode)) - 1, np.diff(np.append(edges, len(self.episode))))
        if space == "native20" and state.shape[-1] == 14:  # RoboTwin 2.0's two arms: TCP poses by forward kinematics
            from ora_ft import robotwin_kin

            self.state, self.action = robotwin_kin.native20(state), robotwin_kin.native20(action)
        elif space == "native20":
            self.state, self.action = spaces.native_state(state), spaces.native_target(state, action)
        elif space in ("delta7", "joint14"):
            self.state, self.action = state, action
        else:
            raise ValueError(space)
        self.history, self.action_offsets = np.array(history), np.array(action_offsets)
        self.chunk = len(action_offsets) // len(history)
        self.action_noise = self.state_noise = 0.0
        self.frames = np.arange(len(self.episode)) if episodes is None else np.flatnonzero(np.isin(self.episode, episodes))

    def camera_name(self, key: str) -> str:
        return NATIVE_CAMERAS[key] if self.space == "native20" else key

    def stats(self) -> dict[str, dict[str, np.ndarray]]:
        """State quantiles for the prompt's bins. A constant dimension (the idle arm) falls in the middle bin."""
        q01, q99 = np.quantile(self.state[self.frames], 0.01, axis=0), np.quantile(self.state[self.frames], 0.99, axis=0)
        flat = q99 - q01 < 1e-4
        return {"observation.state": {"q01": np.where(flat, q01 - 1, q01).astype(np.float32), "q99": np.where(flat, q99 + 1, q99).astype(np.float32)}}

    def set_noise(self, action: float, state: float) -> None:
        """Gaussian noise on the training windows, fresh at every visit.

        An action code changes with tenths of a millimetre, so an exact code can only be memorized. With noise below the codec's
        own error, the target becomes the set of codes that stand for nearly the same motion. `action` is in the action's units
        (grippers stay exact), `state` a fraction of each dimension's 1%-99% range.
        """
        stats = self.stats()["observation.state"]
        self.spread = stats["q99"] - stats["q01"]
        width = self.action.shape[-1]
        self.motion = spaces.JOINTS14.astype(np.float32) if self.space == "joint14" else (np.arange(width) < width - 1).astype(np.float32)
        self.action_noise, self.state_noise = action, state

    def __len__(self) -> int:
        return len(self.frames)

    def _window(self, i: int, offsets: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
        raw = i + offsets
        index = np.clip(raw, self.first[i], self.last[i])
        return index, torch.from_numpy(raw != index)

    def __getitem__(self, k: int) -> dict:
        i = int(self.frames[k])
        item = self.data[i]
        s, s_pad = self._window(i, self.history)
        a, a_pad = self._window(i, self.action_offsets)
        action = self.action[a]
        if self.space == "joint14":  # every chunk relative to the state of its own step
            action = spaces.joint_relative(action, self.state[s].repeat(self.chunk, 0))
        state = torch.from_numpy(self.state[s])
        if self.state_noise:
            state = state + torch.randn_like(state) * self.state_noise * torch.from_numpy(self.spread)
        action = torch.from_numpy(action)
        if self.action_noise:
            action = action + torch.randn_like(action) * self.action_noise * torch.from_numpy(self.motion)
        # LeRobot drops the time axis of a single frame
        out = {self.camera_name(c): item[c] if item[c].ndim == 4 else item[c][None] for c in self.cameras}
        return out | {"observation.state": state, "observation.state_is_pad": s_pad,
                      "action": action, "action_is_pad": a_pad, "task": item["task"]}


def augment(batch: dict, cameras: list[str], wrist: set[str], generator: torch.Generator | None = None) -> None:
    """openpi's image augmentation, one draw per window and camera: 95% crop and +-5 degrees (not on wrist cameras), colour jitter."""
    for cam in cameras:
        x = batch[cam]  # (B, K, C, H, W) in [0, 1]
        b, k, c, h, w = x.shape
        u = lambda lo, hi: torch.empty(b, device=x.device).uniform_(lo, hi, generator=generator)  # noqa: E731
        flat = x.reshape(b * k, c, h, w)
        if cam not in wrist:
            angle, scale = u(-5, 5) * torch.pi / 180, 0.95
            cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
            theta = torch.stack([torch.stack([cos, -sin, u(-0.05, 0.05)], 1), torch.stack([sin, cos, u(-0.05, 0.05)], 1)], 1)
            grid = torch.nn.functional.affine_grid(theta.repeat_interleave(k, 0), flat.shape, align_corners=False)
            flat = torch.nn.functional.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False)
        x = flat.reshape(b, k, c, h, w)
        v = lambda lo, hi: u(lo, hi).view(b, 1, 1, 1, 1)  # noqa: E731
        x = x * v(0.7, 1.3)
        x = (x - x.mean(dim=(1, 2, 3, 4), keepdim=True)) * v(0.6, 1.4) + x.mean(dim=(1, 2, 3, 4), keepdim=True)
        grey = x.mean(dim=2, keepdim=True)
        batch[cam] = ((x - grey) * v(0.5, 1.5) + grey).clamp(0, 1)
