# RoboCasa

**Status: data and evaluation ready, training next.**

Aligned with [Cosmos Policy](https://github.com/NVlabs/cosmos-policy): the 24 RoboCasa kitchen tasks with about 50 human demonstrations
each, as Cosmos Policy released them ([nvidia/RoboCasa-Cosmos-Policy](https://huggingface.co/datasets/nvidia/RoboCasa-Cosmos-Policy)),
and its evaluation protocol (5 scenes x 10 trials per task and seed, 3 seeds), where Cosmos Policy reports 67.1%.

- Data: `python benchmarks/robocasa/convert.py` turns the HDF5 files into a LeRobot dataset (`lerobot/robocasa_cosmos`: left, right and
  wrist cameras at 224x224, 9-D state, 7-D actions).
- Codec: 10 actions in 10 tokens, trained on these actions as for LIBERO.
- Evaluation: `GPUS="0 1 2 3" bash benchmarks/robocasa/run.sh <checkpoint> <output folder>`, in a RoboCasa environment
  (robosuite 1.5) given by `ROBOCASA_ENV`.
- Config: [`configs/full_delta7_c10_h1_aug.yaml`](configs/full_delta7_c10_h1_aug.yaml), the LIBERO recipe (full fine-tune, one step
  per conversation, 10-step codec), 8,000 steps.
