# RoboTwin 2.0

**Status: training, not released yet.**

- Data: [lerobot/robotwin_unified](https://huggingface.co/datasets/lerobot/robotwin_unified), all 50 tasks with 50 clean and 500
  randomized demonstrations each (27,500 episodes), three cameras resized to 320x256. `bash setup/download.sh lerobot/robotwin_unified`
- Actions (`joint14`): 14 joint targets of the two arms, joints relative to the state of the step and grippers absolute.
- Codec: 10 tokens per chunk. Replayed through it, 87 of 100 demonstrations still succeed (94 with the recorded actions; 73 with a
  5-token codec). `python benchmarks/robotwin/replay_codec.py`
- Evaluation: the official protocol (seeds the expert can solve, unseen instructions, official step limits), clean and randomized
  scenes. `GPUS="0 1 2 3" bash benchmarks/robotwin/run.sh <checkpoint> <output folder>`, then `python benchmarks/robotwin/summary.py`.
  `ROBOTWIN_ROOT` is a RoboTwin checkout with its assets, `ROBOTWIN_PYTHON` the Python of its environment.
- Seeds: [`seeds_100.json`](seeds_100.json) holds 100 seeds per task and configuration that RoboTwin's scripted expert solves
  (10,000 in all; the first 20 of each are those of `seeds_official.json`), found the way RoboTwin's `script/eval_policy.py`
  finds them, with [`find_seeds.py`](find_seeds.py) and CuRobo's plan limit raised to 300 s. The evaluation reads them, so it
  needs no motion planner.
- Configs: [`configs/lora_joint14_h1_aug.yaml`](configs/lora_joint14_h1_aug.yaml) (LoRA) and
  [`configs/full_joint14_h1_aug.yaml`](configs/full_joint14_h1_aug.yaml) (full fine-tune, 80 GB GPUs).
