"""How many RoboTwin demonstrations still succeed when their joint targets pass through an action codec?

    cd <RoboTwin> && <RoboTwin python> replay_codec.py --demos <folder with <task>/aloha-agilex_clean_50> --out <file.jsonl> \\
        --codecs none <codec folder> ... --lerobot <LeRobot checkout> --per-task 10 --shard 0/8

Each demonstration's scene is set up from its recorded seed. Every 5 targets are written relative to the state the robot is
in, encoded and decoded: what a policy that always picks the best codes would do. `none` replays the recorded targets.
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from sim import Episode

p = argparse.ArgumentParser()
p.add_argument("--demos", required=True)
p.add_argument("--out", required=True)
p.add_argument("--codecs", nargs="+", default=["none"])
p.add_argument("--lerobot", required=True)
p.add_argument("--tasks", default="")
p.add_argument("--per-task", type=int, default=10)
p.add_argument("--shard", default="0/1")
a = p.parse_args()

spec = importlib.util.spec_from_file_location("action_codec_ora", Path(a.lerobot) / "src/lerobot/policies/ora/action_codec_ora.py")
module = importlib.util.module_from_spec(spec)  # the file alone: RoboTwin's environment has no LeRobot
spec.loader.exec_module(module)
codecs = {Path(c).name: None if c == "none" else module.load_ora_codec(c) for c in a.codecs}
JOINTS = np.array([True] * 6 + [False] + [True] * 6 + [False])


def through(codec, chunk: np.ndarray, state: np.ndarray) -> np.ndarray:
    if codec is None:
        return chunk
    relative = np.where(JOINTS, chunk - state, chunk).astype(np.float32)
    back = codec.decode(codec.encode(torch.from_numpy(relative)[None]))[0].numpy()
    return np.where(JOINTS, back + state, back.clip(0, 1))


root, out = Path(a.demos), Path(a.out)
tasks = a.tasks.split(",") if a.tasks else sorted(d.name for d in root.iterdir() if (d / "aloha-agilex_clean_50/seed.txt").exists())
done = {tuple(json.loads(x)[k] for k in ("task", "demo", "codec")) for x in open(out)} if out.exists() else set()
jobs = [(t, i, c) for i in range(a.per_task) for t in tasks for c in codecs]
index, total = map(int, a.shard.split("/"))
for task, i, name in jobs[index::total]:
    if (task, i, name) in done:
        continue
    folder = root / task / "aloha-agilex_clean_50"
    targets = h5py.File(folder / f"data/episode{i}.hdf5")["joint_action/vector"][1:]  # the state after each recorded step
    t0, episode = time.time(), None
    try:
        episode = Episode(task, "demo_clean", int((folder / "seed.txt").read_text().split()[i]))
        # the last target is held: the demonstrations end as soon as the expert's last motion does
        targets = np.concatenate([targets, np.repeat(targets[-1:], (-len(targets)) % 5 + 10, 0)])
        for s in range(0, len(targets), 5):
            chunk = through(codecs[name], targets[s : s + 5], episode.state())
            if any(episode.step(x) for x in chunk):
                break
        row = dict(success=episode.success, steps=episode.env.take_action_cnt, length=len(targets))
    except Exception as e:  # noqa: BLE001
        row = dict(success=None, error=repr(e)[:200])
    if episode is not None:
        episode.close()
    with open(out, "a") as f:
        f.write(json.dumps(dict(task=task, demo=i, codec=name, seconds=round(time.time() - t0, 1)) | row) + "\n")
    print(task, i, name, row, flush=True)
print("REPLAY_DONE")
