"""RoboTwin 2.0's simulator for one episode at a time, set up as its script/eval_policy.py does.

Runs in RoboTwin's own environment, with RoboTwin's folder as the working directory (its configs use relative paths).
"""

import importlib
import os
import sys

import numpy as np
import yaml

sys.path[:0] = ["./", "./description/utils"]


def env_args(task: str, config: str) -> dict:
    from envs import CONFIGS_PATH

    args = yaml.safe_load(open(f"./task_config/{config}.yml"))
    robots = yaml.safe_load(open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")))
    cameras = yaml.safe_load(open(os.path.join(CONFIGS_PATH, "_camera_config.yml")))
    (robot,) = args["embodiment"]
    folder, head = robots[robot]["file_path"], cameras[args["camera"]["head_camera_type"]]
    robot_config = yaml.safe_load(open(os.path.join(folder, "config.yml")))
    return args | dict(task_name=task, task_config=config, ckpt_setting="ora", policy_name="ora", head_camera_h=head["h"], head_camera_w=head["w"],
                       left_robot_file=folder, right_robot_file=folder, dual_arm_embodied=True, left_embodiment_config=robot_config,
                       right_embodiment_config=robot_config, eval_mode=True, render_freq=0, eval_video_log=False)


def expert_start(env, task: str) -> None:
    """Attributes that three tasks' success checks read but only their scripted expert sets, from the start poses. RoboTwin's
    eval_policy.py runs the expert on the same seed and the same task object first, so they are there in its evaluation."""
    from envs.utils import ArmTag, get_face_prod

    if task == "open_laptop":
        env.arm_tag = ArmTag("left" if get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0]) > 0 else "right")
    elif task in ("place_object_scale", "put_object_cabinet"):
        env.arm_tag = ArmTag("right" if env.object.get_pose().p[0] > 0 else "left")
        if task == "put_object_cabinet":
            env.origin_z = env.object.get_pose().p[2]


class Episode:
    def __init__(self, task: str, config: str, seed: int, index: int = 0):
        self.env = getattr(importlib.import_module(f"envs.{task}"), task)()
        self.env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **env_args(task, config))
        expert_start(self.env, task)

    def state(self) -> np.ndarray:
        """(14,) joint positions and gripper openings, as the demonstrations' `joint_action/vector`."""
        robot = self.env.robot
        return np.array(robot.get_left_arm_jointState() + robot.get_right_arm_jointState(), dtype=np.float32)

    def observe(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        x = self.env.get_obs()
        pictures = {k: x["observation"][k]["rgb"] for k in ("head_camera", "left_camera", "right_camera")}
        return pictures, np.asarray(x["joint_action"]["vector"], dtype=np.float32)

    def step(self, target: np.ndarray) -> bool:
        """One 14-D joint target; True once the episode is over."""
        self.env.take_action(np.asarray(target, dtype=np.float64), action_type="qpos")
        return bool(self.env.eval_success) or self.env.take_action_cnt >= self.env.step_lim

    @property
    def success(self) -> bool:
        return bool(self.env.eval_success)

    def close(self) -> None:
        self.env.close_env()
