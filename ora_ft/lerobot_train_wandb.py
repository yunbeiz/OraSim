"""LeRobot's own trainer (`lerobot-train`, unchanged) with its Trackio logger replaced by Weights & Biases.

    torchrun --nproc-per-node=8 -m ora_ft.lerobot_train_wandb <lerobot-train arguments>

`--trackio.enable/project/run_name` keep their meaning; checkpoints are not uploaded.
"""

import ora_ft.fast_init  # noqa: F401
from lerobot.scripts import lerobot_train
from ora_ft.logger import RunLogger


class WandbTracker:
    def __init__(self, cfg):
        name = cfg.trackio.run_name or cfg.job_name
        tags = ["lerobot-trainer", "lora" if cfg.peft is not None else "full"]
        self.log = RunLogger(cfg.output_dir, name, cfg.to_dict(), project=cfg.trackio.project, group="train", tags=tags)

    def log_dict(self, d, step=None, mode="train", custom_step_key=None):
        self.log.log({f"{mode}/{k}": v for k, v in d.items()}, step=step)

    def log_policy(self, checkpoint_dir):
        pass

    def log_video(self, video_path, step, mode="train"):
        pass

    def finish(self):
        self.log.finish()


lerobot_train.make_trackio_logger = lambda cfg: WandbTracker(cfg) if cfg.trackio.enable else None

if __name__ == "__main__":
    lerobot_train.main()
