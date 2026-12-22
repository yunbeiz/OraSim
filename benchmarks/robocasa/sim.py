"""RoboCasa (24 kitchen tasks, PandaOmron) for one episode at a time, set up as Cosmos Policy's run_robocasa_eval.py does:
held-out object instances (split B), five test scenes (episodes 0-9 scene 0, 10-19 scene 1, ...), environment seed
`seed * episode * 256`, 10 idle steps after the reset, its step limits, success checked after every step.

Runs in a RoboCasa environment (robosuite 1.5, robocasa); `controllers` is Cosmos Policy's robocasa_controller_configs.pkl.
"""

import pickle

import numpy as np

STEP_LIMITS = {
    "PnPCounterToCab": 500, "PnPCabToCounter": 500, "PnPCounterToSink": 700, "PnPSinkToCounter": 500, "PnPCounterToMicrowave": 600,
    "PnPMicrowaveToCounter": 500, "PnPCounterToStove": 500, "PnPStoveToCounter": 500, "OpenSingleDoor": 500, "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000, "CloseDoubleDoor": 700, "OpenDrawer": 500, "CloseDrawer": 500, "TurnOnStove": 500, "TurnOffStove": 500,
    "TurnOnSinkFaucet": 500, "TurnOffSinkFaucet": 500, "TurnSinkSpout": 500, "CoffeeSetupMug": 600, "CoffeeServeMug": 600,
    "CoffeePressButton": 300, "TurnOnMicrowave": 500, "TurnOffMicrowave": 500,
}
SCENES = ((1, 1), (2, 2), (4, 4), (6, 9), (7, 10))
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
BASE = np.array([0.0, 0.0, 0.0, 0.0, -1.0])  # the mobile base stays still


class Episode:
    def __init__(self, task: str, seed: int, index: int, controllers: str):
        import robocasa  # noqa: F401  (registers the kitchen environments)
        import robosuite

        with open(controllers, "rb") as f:
            controller_configs = pickle.load(f)
        self.env = robosuite.make(env_name=task, robots="PandaMobile", controller_configs=controller_configs, camera_names=list(CAMERAS),
                                  camera_widths=224, camera_heights=224, has_renderer=False, has_offscreen_renderer=True, ignore_done=True,
                                  use_object_obs=True, use_camera_obs=True, camera_depths=False, seed=seed * index * 256, obj_instance_split="B",
                                  generative_textures=None, randomize_cameras=False, layout_and_style_ids=(SCENES[(index // 10) % len(SCENES)],),
                                  translucent_robot=False)
        self.env.reset()
        self.language = self.env.get_ep_meta()["lang"]
        for _ in range(10):  # objects settle
            self.obs, *_ = self.env.step(np.zeros(self.env.action_spec[0].shape))
        self.steps, self.limit, self.success = 0, STEP_LIMITS[task], False

    def observe(self) -> tuple[list[np.ndarray], np.ndarray]:
        """Left, right and wrist images upright (the simulator renders them upside down), and the 9-D proprio of the demos."""
        pictures = [np.ascontiguousarray(self.obs[f"{c}_image"][::-1]) for c in CAMERAS]
        state = np.concatenate([self.obs["robot0_gripper_qpos"], self.obs["robot0_eef_pos"], self.obs["robot0_eef_quat"]]).astype(np.float32)
        return pictures, state

    def step(self, action7: np.ndarray) -> bool:
        """One 7-D action (OSC_POSE delta, gripper); True once the episode is over."""
        self.obs, *_ = self.env.step(np.concatenate([np.asarray(action7, dtype=np.float64), BASE]))
        self.steps += 1
        self.success = self.success or bool(self.env._check_success())
        return self.success or self.steps >= self.limit

    def close(self) -> None:
        self.env.close()
