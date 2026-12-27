<div align="center">

# OraSim

### Fine-tuning Ora for Simulation Benchmarks

**Yunbei Zhang · Haiyang Wang**

[**Blog**](https://yunbeizhang.github.io/orasim/) · [**Models**](https://huggingface.co/OraSim) · [**Training curves**](https://wandb.ai/yunbei-zhang/OraSim)

<img src="docs/assets/rollouts.gif" width="100%" alt="OraSim/ora_libero on the four LIBERO suites">

</div>

[Ora](https://github.com/amazon-far/Ora) is Amazon FAR's 9B real-time robot model. We fine-tune it on simulation benchmarks
and release the checkpoints. **It reaches 96.5% on LIBERO and 79.6% on LIBERO-Plus, where most changes are visual, but only
45.4% on LIBERO-PRO, and on LIBERO-MAX it falls from 69.0% to 52.9% when the scene changes during the task. On RoboCasa's 24
kitchen tasks it reaches 48.4%, and on RoboTwin 2.0's 50 two-arm tasks 54.6%.**

## News

- **2026-12-27** · Released [`OraSim/ora_robotwin`](https://huggingface.co/OraSim/ora_robotwin): 54.6% on RoboTwin 2.0's 50 two-arm
  tasks (54.8% clean, 54.4% randomized, 3,290 episodes), trained on 8 B200 GPUs in about 18 h. Fine-tuning in Ora's own action space
  did much worse (about 12%), and Ora without fine-tuning solves 1%: [blog](https://yunbeizhang.github.io/orasim/#robotwin),
  [benchmarks/robotwin](benchmarks/robotwin).
- **2026-12-26** · Released [`OraSim/ora_robocasa`](https://huggingface.co/OraSim/ora_robocasa): 48.4% on RoboCasa's 24 kitchen tasks
  with Cosmos Policy's data and protocol (3,600 episodes), trained on 8 B200 GPUs in 11 h 20 min. What we tried and how it compares
  to other policies: [blog](https://yunbeizhang.github.io/orasim/#robocasa), [benchmarks/robocasa](benchmarks/robocasa).
- **2026-12-23** · Robustness of `ora_libero`: 79.6% on LIBERO-Plus (10,030 episodes), 45.4% on LIBERO-PRO (1,600), and
  69.0% / 52.9% (Base / Dynamic) on all 8,000 LIBERO-MAX cases, 9th of 18 policies on the
  [LIBERO-MAX leaderboard](https://liberomax.github.io/#leaderboard).
- **2026-12-22** · Released [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero) (96.5% on LIBERO) and its LoRA
  counterpart [`OraSim/ora_libero_lora`](https://huggingface.co/OraSim/ora_libero_lora) (95.8%).

## Results

| LIBERO | Spatial | Object | Goal | LIBERO-10 | **Average** |
| --- | --- | --- | --- | --- | --- |
| `ora_libero` (full fine-tune) | 97.6 | 99.6 | 96.4 | 92.4 | **96.5** |
| `ora_libero_lora` (LoRA r32) | 98.0 | 98.6 | 96.4 | 90.2 | **95.8** |

Success rate in %, 50 episodes for each of the 40 tasks (2,000 episodes). Ora without fine-tuning solves none.

**When the scene is perturbed or changes.** The same checkpoint and inference on three LIBERO variants:

| Benchmark | What changes | Episodes | Success |
| --- | --- | --- | --- |
| [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) | camera, lighting, background, sensor noise, layout, instruction wording, robot start | 10,030 | 79.6 |
| [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) | object appearance, instruction wording, swapped object positions, a new task in the same scene | 1,600 | 45.4 |
| [LIBERO-MAX](https://liberomax.github.io/), Base | each case as it is | 8,000 | 69.0 |
| LIBERO-MAX, Dynamic | the same case with one change in the middle of the task | 8,000 | 52.9 |

On the 800-case LIBERO-MAX Lite split the same run gives 68.6 / 52.6. Visual changes barely matter: sensor noise, lighting,
background and camera all stay above 90% on LIBERO-Plus, and reworded instructions score 97.8% on LIBERO-PRO. Changes to where
things are break it: a different robot start leaves 33.6%, swapped object positions 1.2%, and moving the target in the middle
of the task drops LIBERO-MAX from 71.1% to 22.0%.

<p align="center"><img src="docs/assets/robust.svg" width="70%" alt="LIBERO-Plus and LIBERO-PRO success per perturbation type"></p>
<p align="center"><img src="docs/assets/max_events.svg" width="80%" alt="LIBERO-MAX success per event, Base and Dynamic, 1,000 cases each"></p>

**RoboCasa.** The 24 kitchen tasks with [Cosmos Policy](https://github.com/NVlabs/cosmos-policy)'s data (about 50 human
demonstrations per task) and protocol (50 trials per task and seed in 5 held-out kitchens, unseen objects, seeds 195, 196 and 197):

| RoboCasa | Doors and drawers | Knobs, levers, buttons | Coffee machine | Pick and place | **Average** |
| --- | --- | --- | --- | --- | --- |
| `ora_robocasa` (full fine-tune) | 63.1 | 64.9 | 42.4 | 25.2 | **48.4** |

Success rate in %, 3,600 episodes (49.3, 48.4 and 47.5% per seed). On the same data and protocol Cosmos Policy reports 67.1%, and
44.4% when it is trained to predict only actions. Per-task results, what we tried and what did not help are in
[benchmarks/robocasa](benchmarks/robocasa).

<p align="center"><img src="docs/assets/robocasa_tasks.svg" width="70%" alt="RoboCasa success per task, 150 episodes each"></p>

**RoboTwin 2.0.** The 50 two-arm tasks, trained on [`lerobot/robotwin_unified`](https://huggingface.co/datasets/lerobot/robotwin_unified)
(50 clean and 500 randomized demonstrations per task) and tested as RoboTwin's own evaluation does (expert-solvable seeds, unseen
instructions, official step limits):

| RoboTwin 2.0 | Clean | Randomized | **Average** |
| --- | --- | --- | --- |
| `ora_robotwin` (full fine-tune) | 54.8 | 54.4 | **54.6** |

Success rate in %, 1,034 clean and 2,256 randomized episodes, all 50 tasks. Keeping Ora's own end-effector actions and codec instead
of joint targets stays near 12% at every step we checked, although that codec replays the demonstrations well (96 of 100); training
twice as long and LoRA did not help either. Per-task results and what we tried are in [benchmarks/robotwin](benchmarks/robotwin).

<p align="center"><img src="docs/assets/robotwin_steps.svg" width="70%" alt="RoboTwin success against training steps, joint targets against Ora's native actions"></p>

## Models

| Checkpoint | Benchmark | Action codec | Success |
| --- | --- | --- | --- |
| [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero) | LIBERO | [`OraSim/ora_libero_codec`](https://huggingface.co/OraSim/ora_libero_codec) | 96.5% |
| [`OraSim/ora_libero_lora`](https://huggingface.co/OraSim/ora_libero_lora) | LIBERO | [`OraSim/ora_libero_codec`](https://huggingface.co/OraSim/ora_libero_codec) | 95.8% |
| [`OraSim/ora_robocasa`](https://huggingface.co/OraSim/ora_robocasa) | RoboCasa (24 tasks, Cosmos Policy protocol) | [`OraSim/ora_robocasa_codec`](https://huggingface.co/OraSim/ora_robocasa_codec) | 48.4% |
| [`OraSim/ora_robotwin`](https://huggingface.co/OraSim/ora_robotwin) | RoboTwin 2.0 (50 tasks) | [`OraSim/ora_robotwin_codec`](https://huggingface.co/OraSim/ora_robotwin_codec) | 54.6% |

They are standard LeRobot `ora` policies:

```python
from lerobot.policies.ora.modeling_ora import OraPolicy
policy = OraPolicy.from_pretrained("OraSim/ora_libero")
```

## Quick start

```bash
git clone https://github.com/yunbeiz/OraSim && cd OraSim
export ORA_ROOT=/data/ora                 # environment, data and runs go here
bash setup/install.sh && bash setup/download.sh

bash benchmarks/libero/eval.sh OraSim/ora_libero runs/ora_libero_eval    # all GPUs, 2,000 episodes
bash benchmarks/robocasa/run.sh OraSim/ora_robocasa runs/ora_robocasa_eval --seeds 195,196,197 --trials 50   # needs a RoboCasa environment
bash setup/download.sh lerobot/robotwin_unified                                   # RoboTwin training data (80 GB), only to train
bash benchmarks/robotwin/run.sh OraSim/ora_robotwin runs/ora_robotwin_eval        # needs a RoboTwin 2.0 environment
```

The checkpoints expect a new conversation at every step, which these evaluators do. LeRobot's `lerobot-eval` keeps one
conversation per episode, so it doesn't fit them yet.

## How we trained it

<p align="center"><img src="docs/assets/recipe.png" width="85%" alt="LIBERO success after each change"></p>

1. **A new action codec.** Ora's own codec is built for its two-arm robot, and only 63 of 100 LIBERO-Goal demos still succeed
   when replayed through it. A codec trained on LIBERO's 7-D actions (10 actions → 10 tokens) keeps 93.
2. **One step per conversation.** With Ora's 4-step history the model copies its earlier actions and ignores the images.
3. **Full fine-tune** of all 9B weights, learning rate 2.5e-5 to 2.5e-6. LIBERO: 6,000 steps at batch 448, then average the
   weights of steps 5,000, 5,500 and 6,000. RoboCasa: 8,000 steps at batch 512, the last checkpoint. RoboTwin: 15,000 steps at
   batch 384 on RoboTwin's 14 joint targets (5 per chunk in 10 tokens), the last checkpoint.
4. **Inference:** average 8 sampled action chunks, re-plan at every step, and execute the mean of all chunks that cover the step.

```bash
torchrun --standalone --nproc-per-node=7 -m ora_ft.train benchmarks/libero/configs/full_delta7_c10_h1_aug.yaml
torchrun --standalone --nproc-per-node=8 -m ora_ft.train benchmarks/robocasa/configs/full_delta7_c10_h1_aug.yaml
torchrun --standalone --nproc-per-node=8 -m ora_ft.train benchmarks/robotwin/configs/full_joint14_h1_aug.yaml
```

| Compute | LIBERO (`ora_libero`) | RoboCasa (`ora_robocasa`) | RoboTwin 2.0 (`ora_robotwin`) |
| --- | --- | --- | --- |
| GPUs | 7 x A800 (80 GB) | 8 x B200 | 8 x B200 |
| Training | 6,000 steps at batch 448, about 13 h | 8,000 steps at batch 512, 11 h 20 min | 15,000 steps at batch 384, about 18 h |
| Evaluation | 2,000 episodes, a little over 1 h on the same GPUs | 3,600 episodes, about 7 h on the same GPUs | 3,290 episodes, about 30 h on 14 A100s (40 GB) |

The full fine-tunes need 80 GB-class GPUs; evaluation fits on 40 GB A100s (one policy server of about 19 GB per GPU).

Codec training, weight averaging and the runs that didn't make it are in [benchmarks/libero](benchmarks/libero),
[benchmarks/robocasa](benchmarks/robocasa) and [benchmarks/robotwin](benchmarks/robotwin). On RoboTwin the runs that didn't make it
cost another 48 h of the 8 B200s (a run twice as long and one in Ora's own action space) and about 45 h of 7 A100s (LoRA). LIBERO-MAX, LIBERO-PRO and LIBERO-Plus are in [benchmarks/libero_max](benchmarks/libero_max).

## Citation

```bibtex
@misc{zhang2026orasim,
  title  = {OraSim: Fine-tuning Ora for Simulation Benchmarks},
  author = {Zhang, Yunbei and Wang, Haiyang},
  year   = {2026},
  url    = {https://github.com/yunbeiz/OraSim}
}
```

Ora is by [Amazon FAR](https://ora-omni.github.io); its LeRobot policy is
[huggingface/lerobot#5763](https://github.com/huggingface/lerobot/pull/5763). Benchmarks: [LIBERO](https://libero-project.github.io),
[LIBERO-MAX](https://liberomax.github.io/), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [RoboTwin 2.0](https://robotwin-platform.github.io),
[RoboCasa](https://robocasa.ai). Code and checkpoints are Apache-2.0.
