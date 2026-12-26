# RoboCasa

**Released:** [`OraSim/ora_robocasa`](https://huggingface.co/OraSim/ora_robocasa), **48.4%** (1,742 of 3,600 episodes), with its
action codec [`OraSim/ora_robocasa_codec`](https://huggingface.co/OraSim/ora_robocasa_codec). Write-up:
[yunbeizhang.github.io/orasim](https://yunbeizhang.github.io/orasim/#robocasa).

Aligned with [Cosmos Policy](https://github.com/NVlabs/cosmos-policy): the 24 RoboCasa kitchen tasks with about 50 human demonstrations
each, as Cosmos Policy released them ([nvidia/RoboCasa-Cosmos-Policy](https://huggingface.co/datasets/nvidia/RoboCasa-Cosmos-Policy),
the successful ones), and its evaluation protocol: for each task and seed, 50 trials in 5 held-out kitchens (10 each) with unseen object
instances and the task's own step limit, over seeds 195, 196 and 197 (3,600 episodes).

## Results

| Seed 195 | Seed 196 | Seed 197 | **Average** |
| --- | --- | --- | --- |
| 49.3 | 48.4 | 47.5 | **48.4** |

| Doors and drawers | | Knobs, levers and buttons | | Coffee machine and pick and place | |
| --- | --- | --- | --- | --- | --- |
| CloseDrawer | 98.7 | TurnOffMicrowave | 95.3 | CoffeePressButton | 61.3 |
| CloseSingleDoor | 73.3 | TurnOnMicrowave | 86.0 | CoffeeServeMug | 49.3 |
| OpenDrawer | 58.7 | TurnOffSinkFaucet | 81.3 | CoffeeSetupMug | 16.7 |
| OpenSingleDoor | 56.0 | TurnSinkSpout | 66.0 | PnPSinkToCounter | 42.7 |
| OpenDoubleDoor | 50.0 | TurnOnSinkFaucet | 56.0 | PnPStoveToCounter | 34.7 |
| CloseDoubleDoor | 42.0 | TurnOnStove | 51.3 | PnPCounterToStove | 32.0 |
| | | TurnOffStove | 18.0 | PnPCounterToCab | 31.3 |
| | | | | PnPCounterToSink | 30.0 |
| | | | | PnPCounterToMicrowave | 14.0 |
| | | | | PnPCabToCounter | 11.3 |
| | | | | PnPMicrowaveToCounter | 5.3 |
| **Group** | **63.1** | | **64.9** | coffee **42.4**, pick and place **25.2** | |

Success rate in %, 150 episodes per task (3 seeds x 50).

<p align="center"><img src="../../docs/assets/robocasa_tasks.svg" width="75%" alt="RoboCasa success per task, 150 episodes each, with 95% intervals"></p>

The same protocol and data as reported by others (we did not rerun these):

| Method | Predicts or takes in besides actions | Success | Reported in |
| --- | --- | --- | --- |
| FP3 | 3D input | 42.9 | Hi3R-VLA, Table 2 |
| Cosmos Policy, actions only (its ablation) | | 44.4 | Cosmos Policy, Table 5 |
| **OraSim (`ora_robocasa`)** | | **48.4** | |
| UVA | future frames | 50.0 | Cosmos Policy, Table 2 |
| π0.5 | | 52.9 | Hi3R-VLA, Table 2 |
| Cosmos Policy | future frames, value | 67.1 | Cosmos Policy, Table 2 |
| SA-WAM | future frames, depth | 76.6 | Hi3R-VLA, Table 2 |
| Hi3R-VLA | 3D input | 78.8 | Hi3R-VLA, Table 2 |

[Cosmos Policy](https://arxiv.org/abs/2601.16163), [Hi3R-VLA](https://arxiv.org/abs/2611.31535). With 300 demonstrations per task,
π0 reaches 62.5% and GR00T-N1.5 64.1% (Cosmos Policy, Table 2).

## Reproduce

**Environment.** The simulator runs in its own Python environment, installed as Cosmos Policy installs it (its RoboCasa fork with
robosuite 1.5; we used robocasa edd9a32, robosuite 1.5.1, MuJoCo 3.2.6 and the kitchen assets). The simulators talk to the policy
server through a socket, so the two environments stay apart. Set `ROBOCASA_ENV` to a script that activates that environment,
`ROBOCASA_PYTHON` to its Python and `ROBOCASA_CONTROLLERS` to Cosmos Policy's
`cosmos_policy/experiments/robot/robocasa/robocasa_controller_configs.pkl`.

**Data.** Cosmos Policy's demonstrations as a LeRobot dataset (`lerobot/robocasa_cosmos`: left, right and wrist cameras at 224x224,
9-D state, 7-D arm actions, 306,204 frames):

```bash
python -c "from huggingface_hub import snapshot_download as s; s('nvidia/RoboCasa-Cosmos-Policy', repo_type='dataset', allow_patterns=['success_only/*'], local_dir='$ORA_ROOT/data/RoboCasa-Cosmos-Policy')"
python benchmarks/robocasa/convert.py $ORA_ROOT/data/RoboCasa-Cosmos-Policy
```

**Codec.** Ours, or one trained the same way (10 actions in 10 tokens):

```bash
python -c "from huggingface_hub import snapshot_download as s; s('OraSim/ora_robocasa_codec', local_dir='$ORA_ROOT/codecs/robocasa_delta7_c10t10')"
python -m ora_ft.train_codec --data $HF_LEROBOT_HOME/lerobot/robocasa_cosmos --out $ORA_ROOT/codecs/robocasa_delta7_c10t10 --chunk 10 --tokens 10
```

**Training.** [`configs/full_delta7_c10_h1_aug.yaml`](configs/full_delta7_c10_h1_aug.yaml): the LIBERO recipe (full fine-tune, one
step per conversation, image augmentation, the RoboCasa codec), 8,000 steps at 64 per GPU.

```bash
torchrun --standalone --nproc-per-node=8 -m ora_ft.train benchmarks/robocasa/configs/full_delta7_c10_h1_aug.yaml
```

On 8 B200 GPUs (global batch 512, about 38 GB per GPU) this took 11 h 20 min, about 13 passes over the data. At the end the model
reproduces 99.4% of the training action tokens while the validation loss has risen from 5.1 (step 1,000) to about 9.4. Curves: run
`robocasa_full_8gpu` in [wandb.ai/yunbei-zhang/OraSim](https://wandb.ai/yunbei-zhang/OraSim).

**Evaluation.**

```bash
bash benchmarks/robocasa/run.sh OraSim/ora_robocasa runs/ora_robocasa_eval --seeds 195,196,197 --trials 50
```

One policy server per GPU (about 19 GB) shared by `WORKERS` simulators (default 8; use 3 to 6 on 40 GB GPUs). `SERVE` defaults to the
released inference, `--samples 8 --temperature 1.0 --adaptive 0 --execute 1 --ensemble 0`: at every step 8 chunks are drawn and
averaged, and each executed action is the mean of all chunks that cover its step. On 8 B200 GPUs the 3,600 episodes take about 7 hours.

## What we tried

Each change was compared with the released checkpoint and inference on the same seed-195 episodes (same kitchen, objects and seed).
Runs that were stopped early cover fewer episodes, all 24 tasks each.

| Change | Episodes | Released | Changed | Difference [95% CI] |
| --- | --- | --- | --- | --- |
| None: the released checkpoint again, on another machine (B200) | 1,200 | 48.8 | 49.3 | +0.5 [-1.8, +2.8] |
| Checkpoint at step 4,000 instead of 8,000 | 1,200 | 48.8 | 47.8 | -0.9 [-3.5, +1.7] |
| Codec with 30 tokens per 10 actions | 620 | 51.0 | 48.4 | -2.6 [-6.5, +1.3] |
| Codec with 40 tokens per 10 actions | 1,200 | 48.8 | 45.3 | -3.5 [-6.4, -0.6] |
| 16 sampled chunks instead of 8 | 600 | 51.3 | 50.3 | -1.0 [-4.3, +2.3] |
| Temperature 0.5 instead of 1.0 | 205 | 56.1 | 54.1 | -2.0 [-7.4, +3.5] |
| Chunks weighted to the newest, exp(-0.3 x age) (`--ensemble 0.3`) | 600 | 51.3 | 42.2 | -9.2 [-12.8, -5.5] |
| Newest chunk only, no averaging (no `--ensemble`) | 181 | 57.5 | 42.5 | -14.9 [-21.9, -8.0] |

<p align="center"><img src="../../docs/assets/robocasa_tried.svg" width="75%" alt="Change in RoboCasa success of each tried setting"></p>

- **Run-to-run noise.** The same checkpoint on another machine changes the outcome of 200 of the 1,200 episodes (103 one way, 97 the
  other), so differences of 2 to 3 points on 1,200 episodes are noise.
- **Training length.** Step 4,000 and step 8,000 score the same. Discrete action tokens are memorized, as on LIBERO.
- **Codec.** Replayed through the released codec (each 10-action chunk encoded and decoded), 154 of 249 training demonstrations still
  succeed, against 237 with the recorded actions. Re-encoding at every step and averaging the overlapping chunks, as at inference, the
  released codec keeps 188, the 40-token codec 219 and no codec 238. The 40-token policy is nonetheless worse and takes 3.8 times as
  long per step. A codec writing 20 actions in 20 tokens replayed worse than the released one and was not trained.
- **Inference.** Averaging over all chunks that cover a step matters most; more samples or a lower temperature do not help.
- **LoRA.** A rank-32 LoRA adapter trained the same way reaches 36.9% over the full 3,600 episodes (36.8, 38.2 and 35.8% per seed).
