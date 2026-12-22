# OraSim

Fine-tuned checkpoints of Amazon FAR's [Ora](https://github.com/amazon-far/Ora) (9B, [lerobot/ora](https://huggingface.co/lerobot/ora))
for simulation benchmarks, with the code to train and evaluate them. The checkpoints are standard LeRobot `ora` policies:
they load with `OraPolicy.from_pretrained`, and their action codecs with `--policy.action_codec`.

**[Blog post](https://yunbeizhang.github.io/orasim/)** · **[Models on Hugging Face](https://huggingface.co/OraSim)** · **[Training curves on W&B](https://wandb.ai/yunbei-zhang/OraSim)**

## News

- **2026-12-22** · LIBERO checkpoint [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero): **96.5%** average success over
  the 2,000 episodes of the standard protocol, and 60.4% / 46.9% (Base / Dynamic) on LIBERO-MAX Lite. LIBERO-Plus, LIBERO-PRO
  and the full LIBERO-MAX are being evaluated.
- **Ongoing** · RoboTwin 2.0 (50 tasks, clean and randomized scenes): training.
- **Ongoing** · RoboCasa (24 kitchen tasks, the Cosmos Policy protocol): data and evaluation ready, training next.

## Models

| Benchmark | Checkpoint | Action codec | Result | Status |
| --- | --- | --- | --- | --- |
| LIBERO | [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero) | [`OraSim/ora_libero_codec`](https://huggingface.co/OraSim/ora_libero_codec) | 96.5% | released |
| LIBERO (LoRA r32 adapter) | [`OraSim/ora_libero_lora`](https://huggingface.co/OraSim/ora_libero_lora) | [`OraSim/ora_libero_codec`](https://huggingface.co/OraSim/ora_libero_codec) | 95.8% | released |
| RoboTwin 2.0 | | | | training |
| RoboCasa | | | | next |

## LIBERO

| Spatial | Object | Goal | LIBERO-10 | Average |
| --- | --- | --- | --- | --- |
| 97.6 | 99.6 | 96.4 | 92.4 | **96.5** |

Success rate in %, 50 episodes for each of the 40 tasks (the benchmark's fixed initial states), so 2,000 episodes. Ora as
released solves none of 200 LIBERO episodes (50 per suite) without fine-tuning.

<p align="center">
  <img src="docs/assets/rollouts.gif" width="100%" alt="Rollouts of OraSim/ora_libero on the four LIBERO suites">
</p>

**Robustness.** On [LIBERO-MAX](https://liberomax.github.io/) Lite (800 cases), each case runs the same episode twice: once as
it is (Base) and once with a change in the middle of the task (Dynamic). Changes of appearance (lighting, theme, camera, obstacles)
cost little; moving the target or the receptacle while the robot is on its way costs the most.

<p align="center"><img src="docs/assets/libero_max_lite.svg" width="80%" alt="LIBERO-MAX Lite, Base and Dynamic success per event"></p>

| Benchmark | Episodes | Result |
| --- | --- | --- |
| LIBERO-MAX Lite | 800 cases, two episodes each | Base 60.4, Dynamic 46.9 (LoRA: 42.2, 30.6) |
| LIBERO-PRO (object, swap, language, task) | 1,600 | running |
| LIBERO-Plus | 10,030 | running |
| LIBERO-MAX (full) | 8,000 cases | running |

## How it was trained

1. **A new action codec.** Ora writes each chunk of actions as a few tokens of a learned codec, and the released codec is made for
   its bimanual robot (20-D poses). Replayed through it, 63 of 100 LIBERO-Goal demonstrations still succeed. We train a LeRobot
   `ora_fsq` codec on LIBERO's own 7-D actions instead: 10 actions as 10 tokens of 4,096 codes, 1.5 mm median position error,
   93 of 100 demonstrations succeed after replay (94 with the recorded actions).
2. **One step per conversation** (`n_history_steps: 1`). With the default window of four steps, the model learns to continue the
   actions it wrote before and hardly looks at the images (4.5% at step 1,000, against 71.0% without history).
3. **Full fine-tune** of all 9B parameters on [`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) (the four suites,
   1,693 demonstrations): FSDP2 on 7 × 80 GB GPUs, global batch 448, 6,000 steps, learning rate 2.5e-5 with a cosine decay to
   2.5e-6, openpi's image augmentation. The release averages the weights of steps 5,000, 5,500 and 6,000.
4. **Inference**: 8 chunks drawn at temperature 1.0 and averaged, re-planned at every step.

<p align="center"><img src="docs/assets/recipe.svg" width="85%" alt="LIBERO success after each change"></p>

The loss curves of the released run and its LoRA counterpart are public on [W&B](https://wandb.ai/yunbei-zhang/OraSim). Each row changes one thing; the number of episodes behind each score is in brackets. Details and the runs that did not make it are in
[benchmarks/libero](benchmarks/libero).

## Quick start

```bash
git clone https://github.com/yunbeiz/OraSim && cd OraSim
export ORA_ROOT=/data/ora      # everything that is not code: environment, caches, data, runs
bash setup/install.sh          # LeRobot with the Ora policy, pinned versions
bash setup/download.sh         # lerobot/ora and lerobot/libero
source setup/env.sh
```

**Evaluate** the released checkpoint on LIBERO (8 GPUs, 2,000 episodes):

```bash
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i python -m ora_ft.eval_libero --ckpt OraSim/ora_libero --out runs/ora_libero_eval --episodes 50 --shard $i/8 \
    --samples 8 --temperature 1.0 --adaptive 0 --execute 1 --ensemble 0 &
done; wait
python -m ora_ft.eval_summary runs/ora_libero_eval
```

**Load it in LeRobot**:

```python
from lerobot.policies.ora.modeling_ora import OraPolicy
policy = OraPolicy.from_pretrained("OraSim/ora_libero")   # inputs: observation.images.image, observation.images.image2, observation.state
```

The checkpoint was trained with one step per conversation, so it should start a new conversation at every step; this repository's
evaluators do so. LeRobot's `OraPolicy` keeps one conversation per episode, so `lerobot-eval` is not suited to it yet. LeRobot's
`select_action` also draws a single chunk, where the numbers above average eight.

**Train** the codec and the policy:

```bash
python -m ora_ft.train_codec --data $HF_LEROBOT_HOME/lerobot/libero --out $ORA_ROOT/codecs/libero_delta7_c10t10 --chunk 10 --tokens 10
torchrun --standalone --nproc-per-node=7 -m ora_ft.train benchmarks/libero/configs/full_delta7_c10_h1_aug.yaml
python tools/average_checkpoints.py $ORA_ROOT/runs/soup_56 \
  $ORA_ROOT/runs/libero_full_delta7_c10_h1_aug/checkpoints/{005000,005500,006000}/pretrained_model
```

LIBERO-MAX, LIBERO-PRO and LIBERO-Plus run in their own simulator environment, next to a policy server on each GPU:
see [benchmarks/libero_max](benchmarks/libero_max).

## Layout

```
setup/        environment and downloads
ora_ft/       action spaces, data, trainer (LoRA or full), codec training, batched inference, policy server, LIBERO evaluation
benchmarks/   one folder per benchmark: configs, codec checks, evaluation
tools/        weight averaging, supervision, checkpoint evaluation, Hub upload
tests/        data and inference parity with LeRobot
docs/         figures and rollout videos used in this README
```

## Acknowledgements

Ora is by [Amazon FAR](https://ora-omni.github.io); the LeRobot policy is by the LeRobot team
([huggingface/lerobot#5763](https://github.com/huggingface/lerobot/pull/5763)). Benchmarks: [LIBERO](https://libero-project.github.io),
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
[LIBERO-MAX](https://liberomax.github.io/), [RoboTwin 2.0](https://robotwin-platform.github.io) and
[RoboCasa](https://robocasa.ai). The image augmentation follows [openpi](https://github.com/Physical-Intelligence/openpi).

Code and checkpoints are released under Apache-2.0, as Ora and LeRobot are.

```bibtex
@misc{zhang2026orasim,
  title  = {OraSim: Fine-tuning Ora for Simulation Benchmarks},
  author = {Zhang, Yunbei and Wang, Haiyang},
  year   = {2026},
  url    = {https://github.com/yunbeiz/OraSim}
}
```
