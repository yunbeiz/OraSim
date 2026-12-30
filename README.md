<div align="center">

# OraSim

### Fine-tuning Ora for Simulation Benchmarks

**Yunbei Zhang · Haiyang Wang**

[![Blog](https://img.shields.io/badge/Blog-OraSim-f26a2a?style=flat)](https://yunbeizhang.github.io/orasim/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-OraSim-ffcc4d?style=flat)](https://huggingface.co/OraSim)
[![Training curves](https://img.shields.io/badge/W%26B-Training%20curves-ffbe00?style=flat&logo=weightsandbiases&logoColor=black)](https://wandb.ai/yunbei-zhang/OraSim)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat)](LICENSE)

<a href="https://yunbeizhang.github.io/orasim/"><img src="docs/assets/orasim_teaser.gif" width="100%" alt="OraSim: Ora, how we fine-tune it, and results on LIBERO, RoboCasa and RoboTwin 2.0"></a>

</div>

[Ora](https://github.com/amazon-far/Ora) is Amazon FAR's open 9B robot model. OraSim is an unofficial implementation that
fine-tunes it on standard simulation benchmarks (LIBERO, RoboCasa and RoboTwin 2.0) and releases the code and checkpoints.

## News

- **2026-12-27** · [`OraSim/ora_robotwin`](https://huggingface.co/OraSim/ora_robotwin) is out: 54.6% on RoboTwin 2.0's 50 two-arm tasks.
- **2026-12-26** · [`OraSim/ora_robocasa`](https://huggingface.co/OraSim/ora_robocasa) is out: 48.4% on RoboCasa's 24 kitchen tasks.
- **2026-12-23** · `ora_libero` on LIBERO's harder variants: 79.6% on LIBERO-Plus, 45.4% on LIBERO-PRO, 52.9% on LIBERO-MAX.
- **2026-12-22** · [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero) is out: 96.5% on LIBERO.

## Results

| Benchmark | Model | Success (%) |
| --- | --- | --- |
| LIBERO (40 tasks) | [`ora_libero`](https://huggingface.co/OraSim/ora_libero) | **96.5** |
| LIBERO-Plus (perturbed scenes) | `ora_libero` | 79.6 |
| LIBERO-MAX (a change during the task) | `ora_libero` | 52.9 |
| LIBERO-PRO (objects and tasks changed) | `ora_libero` | 45.4 |
| RoboCasa (24 kitchen tasks) | [`ora_robocasa`](https://huggingface.co/OraSim/ora_robocasa) | **48.4** |
| RoboTwin 2.0 (50 two-arm tasks) | [`ora_robotwin`](https://huggingface.co/OraSim/ora_robotwin) | **54.6** |

Each benchmark uses its standard protocol (for RoboCasa, Cosmos Policy's); per-task results are in [benchmarks/](benchmarks) and the
[blog](https://yunbeizhang.github.io/orasim/). Changes to how a LIBERO scene looks cost little, while changes to where things are
cost almost everything:

<p align="center"><img src="docs/assets/robust.svg" width="75%" alt="LIBERO-Plus and LIBERO-PRO success per perturbation type"></p>

## Models

| Benchmark | Fine-tuned model | Action codec |
| --- | --- | --- |
| LIBERO | [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero) | [`OraSim/ora_libero_codec`](https://huggingface.co/OraSim/ora_libero_codec) |
| RoboCasa | [`OraSim/ora_robocasa`](https://huggingface.co/OraSim/ora_robocasa) | [`OraSim/ora_robocasa_codec`](https://huggingface.co/OraSim/ora_robocasa_codec) |
| RoboTwin 2.0 | [`OraSim/ora_robotwin`](https://huggingface.co/OraSim/ora_robotwin) | [`OraSim/ora_robotwin_codec`](https://huggingface.co/OraSim/ora_robotwin_codec) |

Each model is a standard LeRobot `ora` policy; the codec is needed only to fine-tune further.

```python
from lerobot.policies.ora.modeling_ora import OraPolicy
policy = OraPolicy.from_pretrained("OraSim/ora_libero")   # or "OraSim/ora_robocasa", "OraSim/ora_robotwin"
```

## Evaluate

```bash
git clone https://github.com/yunbeiz/OraSim && cd OraSim
export ORA_ROOT=/data/ora                       # environment, data and runs go here
bash setup/install.sh && bash setup/download.sh

bash benchmarks/libero/eval.sh OraSim/ora_libero runs/libero                                  # LIBERO, all GPUs
bash benchmarks/robocasa/run.sh OraSim/ora_robocasa runs/robocasa --seeds 195,196,197 --trials 50   # needs a RoboCasa environment
bash benchmarks/robotwin/run.sh OraSim/ora_robotwin runs/robotwin                             # needs a RoboTwin 2.0 environment
```

The checkpoints start a new conversation at every step, which these evaluators do (LeRobot's `lerobot-eval` keeps one per episode).
LIBERO-Plus, LIBERO-PRO and LIBERO-MAX are run as in [benchmarks/libero_max](benchmarks/libero_max).

## Train

We use one recipe for all three benchmarks:

1. **A new action codec for each robot.** Ora's codec is built for its own two-arm robot; we train one on each benchmark's actions.
2. **One step per conversation.** Each training sample is the task, the current images and state, and one chunk of actions.
3. **A full fine-tune** of all 9B weights, then at inference **8 sampled chunks averaged**, re-planning after every action.

```bash
python -m ora_ft.train_codec --data $HF_LEROBOT_HOME/lerobot/libero --out $ORA_ROOT/codecs/libero_delta7_c10t10 --chunk 10 --tokens 10
torchrun --standalone --nproc-per-node=7 -m ora_ft.train benchmarks/libero/configs/full_delta7_c10_h1_aug.yaml
torchrun --standalone --nproc-per-node=8 -m ora_ft.train benchmarks/robocasa/configs/full_delta7_c10_h1_aug.yaml
torchrun --standalone --nproc-per-node=8 -m ora_ft.train benchmarks/robotwin/configs/full_joint14_h1_aug.yaml
```

The full fine-tunes need 80 GB GPUs. Data, codecs and what else we tried are in each benchmark's folder:
[libero](benchmarks/libero), [robocasa](benchmarks/robocasa), [robotwin](benchmarks/robotwin).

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
[huggingface/lerobot#5763](https://github.com/huggingface/lerobot/pull/5763). Code and checkpoints are Apache-2.0.
