"""LIBERO environments in worker processes, with the observation conventions of the training data."""

import multiprocessing as mp
import os

import numpy as np

MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}  # as openpi / OpenVLA
NO_OP = [0.0] * 6 + [-1.0]


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - w * w)
    return np.zeros(3) if np.isclose(den, 0.0) else quat[:3] * 2.0 * np.arccos(w) / den


def observe(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
    return obs["agentview_image"][::-1, ::-1].copy(), obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(), state.astype(np.float32)


def simulate(pipe) -> None:
    """A simulator process. It is given a task and initial states, and for each of them reports observations and gets action chunks."""
    from libero.libero.envs import OffScreenRenderEnv

    from ora_ft.client import combine
    from ora_ft.spaces import target_to_action

    while (job := pipe.recv()) is not None:
        env = OffScreenRenderEnv(bddl_file_name=job["bddl"], camera_heights=256, camera_widths=256)
        env.seed(job["seed"])
        for i, init in job["inits"]:
            env.reset()
            obs = env.set_init_state(init)
            for _ in range(job["wait"]):
                obs, *_ = env.step(NO_OP)
            steps, done, frames, plans = 0, False, [], []
            while steps < job["max_steps"] and not done:
                seen = observe(obs)
                if job["video"] and i < job["episodes_on_video"]:
                    frames.append(seen[0])
                pipe.send(("observation", seen, steps))
                plans = [(s, c) for s, c in plans if s + len(c) > steps] + [(steps, pipe.recv())]
                for action in combine(plans, steps, job["execute"] or len(plans[-1][1]), job["ensemble"]):
                    if job["native"]:
                        action = target_to_action(action, observe(obs)[2])
                    obs, _, done, _ = env.step(np.asarray(action, dtype=np.float64).tolist())
                    steps += 1
                    if done or steps >= job["max_steps"]:
                        break
            if frames:
                write_video(f"{job['video']}_{i}_{'ok' if done else 'fail'}.mp4", frames)
            pipe.send(("episode", i, bool(done), steps))
        env.close()
        pipe.send(("idle",))


def write_video(path: str, frames: list[np.ndarray], fps: int = 4) -> None:
    import cv2

    video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frames[0].shape[1::-1])
    for frame in frames:
        video.write(frame[..., ::-1])
    video.release()


class Task:
    def __init__(self, suite: str, index: int):
        from libero.libero import benchmark, get_libero_path

        bench = benchmark.get_benchmark_dict()[suite]()
        task = bench.get_task(index)
        self.suite, self.index, self.language, self.max_steps = suite, index, task.language, MAX_STEPS[suite]
        self.inits = bench.get_task_init_states(index)
        self.bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)


class Simulators:
    """Simulator processes that each run whole episodes on their own."""

    def __init__(self, n: int):
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for _ in range(n):
            here, there = ctx.Pipe()
            proc = ctx.Process(target=simulate, args=(there,), daemon=True)
            proc.start()
            there.close()
            self.pipes.append(here)
            self.procs.append(proc)

    @staticmethod
    def start(pipe, task: Task, inits: list[int], native: bool, video: str | None = None, episodes_on_video: int = 0, seed: int = 7, wait: int = 10,
              execute: int | None = None, ensemble: float | None = None) -> None:
        pipe.send(dict(bddl=task.bddl, inits=[(i, np.asarray(task.inits[i % len(task.inits)])) for i in inits], max_steps=task.max_steps, native=native,
                       video=video, episodes_on_video=episodes_on_video, seed=seed, wait=wait, execute=execute, ensemble=ensemble))

    def close(self) -> None:
        for pipe in self.pipes:
            pipe.send(None)
        for proc in self.procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
