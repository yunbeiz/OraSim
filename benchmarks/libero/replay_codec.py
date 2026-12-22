"""How much do the action codecs cost? Replays LIBERO's demonstrations with their actions passed through a codec.

    CUDA_VISIBLE_DEVICES=7 python benchmarks/libero/replay_codec.py --demos $ORA_ROOT/demos/libero_goal --suite libero_goal --per-task 10

`raw` replays the recorded actions. `delta7` encodes and decodes every 5-action chunk with the new codec. `native20` uses the
released codec: the chunk's target poses relative to its first state, decoded, anchored on the replay's own state.
"""

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def episode(job):
    import h5py
    import torch

    torch.set_num_threads(1)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from lerobot.policies.ora.action_codec_ora import OraActionCodec, load_ora_codec
    from ora_ft import spaces
    from ora_ft.libero_env import NO_OP, quat2axisangle

    file, suite, demos, codec_dir, native_dir, modes = job
    bench = benchmark.get_benchmark_dict()[suite]()
    name = Path(file).stem.removesuffix("_demo")
    task = next(t for t in bench.tasks if t.name == name)
    env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file), camera_heights=64, camera_widths=64)
    codec, native = load_ora_codec(codec_dir), load_ora_codec(native_dir)
    del OraActionCodec
    st = lambda o: np.concatenate([o["robot0_eef_pos"], quat2axisangle(o["robot0_eef_quat"]), o["robot0_gripper_qpos"]]).astype(np.float64)  # noqa: E731
    out = []
    with h5py.File(file) as h:
        for d in demos:
            key = f"demo_{d}"
            if key not in h["data"]:
                continue
            actions, init = h[f"data/{key}/actions"][:], h[f"data/{key}/states"][0]
            size = codec.chunk_length
            n = len(actions) // size * size + (size if len(actions) % size else 0)
            padded = np.concatenate([actions, np.tile(NO_OP[:6] + [actions[-1][6]], (n - len(actions) + 30, 1))]).astype(np.float32)
            record = {}
            for mode in modes:
                env.reset()
                obs, ok, states = env.set_init_state(init), False, []
                for t in range(0, len(padded), 5 if mode == "native20" else size):
                    chunk = padded[t : t + (5 if mode == "native20" else size)]
                    if mode == "raw":
                        play = chunk
                    elif mode == "delta7":
                        play = codec.decode(codec.encode(torch.from_numpy(chunk[None])))[0].numpy()
                    else:
                        ref = record["states"][t : t + 5]
                        if len(ref) < 5:
                            break
                        rel = spaces.relative_chunk(spaces.native_target(ref, chunk), spaces.native_state(ref[0])[None])
                        dec = native.decode(native.encode(torch.from_numpy(rel[None].astype(np.float32))))[0].numpy()
                        play = spaces.absolute_chunk(dec, spaces.native_state(st(obs))[None])
                    for a in play:
                        states.append(st(obs))
                        if mode == "native20":
                            a = spaces.target_to_action(a, states[-1])
                        obs, _, done, _ = env.step(np.asarray(a, dtype=np.float64).tolist())
                        ok |= bool(done)
                record[mode] = ok
                if mode == "raw":
                    record["states"] = np.stack(states)
            record.pop("states", None)
            out.append(dict(task=name, demo=d, **record))
    env.close()
    return out


if __name__ == "__main__":
    import multiprocessing as mp

    p = argparse.ArgumentParser()
    p.add_argument("--demos", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--per-task", type=int, default=10)
    p.add_argument("--codec", default=os.environ["ORA_ROOT"] + "/codecs/libero_delta7")
    p.add_argument("--native", default=os.environ["ORA_ROOT"] + "/codecs/ora_released")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--modes", default="raw,delta7,native20")
    p.add_argument("--out", help="default: $ORA_ROOT/codecs/replay_<suite>.json")
    a = p.parse_args()
    if not os.path.exists(a.native):  # the released codec, taken out of the checkpoint
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from safetensors.torch import save_file

        os.makedirs(a.native)
        with safe_open(hf_hub_download("lerobot/ora", "model.safetensors"), "pt") as f:
            save_file({k.removeprefix("action_codec."): f.get_tensor(k) for k in f.keys() if k.startswith("action_codec.")}, a.native + "/model.safetensors")  # noqa: SIM118
        json.dump(json.load(open(hf_hub_download("lerobot/ora", "config.json")))["action_codec_config"], open(a.native + "/config.json", "w"))
    jobs = [(f, a.suite, list(range(k, a.per_task, 2)), a.codec, a.native) for f in sorted(glob.glob(a.demos + "/*.hdf5")) for k in (0, 1)]
    jobs = [(*j, a.modes.split(",")) for j in jobs]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = [r for part in ex.map(episode, jobs) for r in part]
    modes = a.modes.split(",")
    for mode in modes:
        print(f"{mode:9s} {100 * np.mean([r[mode] for r in rows]):.1f}%  ({sum(r[mode] for r in rows)}/{len(rows)})")
    solved = [r for r in rows if r["raw"]]
    print("of the demonstrations that replay successfully:", {m: f"{sum(r[m] for r in solved)}/{len(solved)}" for m in modes if m != "raw"})
    json.dump(rows, open(a.out or os.environ["ORA_ROOT"] + f"/codecs/replay_{a.suite}.json", "w"))
