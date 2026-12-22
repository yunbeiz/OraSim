<div align="center">

# OraSim

### Fine-tuning Ora for Simulation Benchmarks

**Yunbei Zhang · Haiyang Wang**

[**Blog**](https://yunbeizhang.github.io/orasim/) · [**Models**](https://huggingface.co/OraSim) · [**Training curves**](https://wandb.ai/yunbei-zhang/OraSim)

<img src="docs/assets/rollouts.gif" width="100%" alt="OraSim/ora_libero on the four LIBERO suites">

</div>

[Ora](https://github.com/amazon-far/Ora) is Amazon FAR's 9B real-time robot model. We fine-tune it on simulation benchmarks
and release the checkpoints. **It reaches 96.5% on LIBERO, but drops to 46.9% on LIBERO-MAX, where the scene changes during
the task.**

## News

- **2026-12-22** · Released [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero) (96.5% on LIBERO) and its LoRA
  counterpart [`OraSim/ora_libero_lora`](https://huggingface.co/OraSim/ora_libero_lora) (95.8%).
- **Coming soon** · RoboTwin 2.0 and RoboCasa checkpoints (training now); LIBERO-PRO, LIBERO-Plus and full LIBERO-MAX results.

## Results

<p align="center"><img src="docs/assets/overview.png" width="85%" alt="LIBERO and LIBERO-MAX Lite, LoRA and full fine-tune"></p>

| LIBERO | Spatial | Object | Goal | LIBERO-10 | **Average** |
| --- | --- | --- | --- | --- | --- |
| `ora_libero` (full fine-tune) | 97.6 | 99.6 | 96.4 | 92.4 | **96.5** |
| `ora_libero_lora` (LoRA r32) | 98.0 | 98.6 | 96.4 | 90.2 | **95.8** |

Success rate in %, 50 episodes for each of the 40 tasks (2,000 episodes). Ora without fine-tuning solves none.

**When the scene changes.** [LIBERO-MAX](https://liberomax.github.io/) Lite runs each of 800 episodes twice: as it is (Base),
and with one change in the middle of the task (Dynamic). Lighting, theme and camera changes barely matter. Moving the target or
the receptacle while the robot reaches for it breaks most episodes.

<p align="center"><img src="docs/assets/max_events.png" width="80%" alt="LIBERO-MAX Lite success per event"></p>

## Models

| Checkpoint | Benchmark | Action codec | Success |
| --- | --- | --- | --- |
| [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero) | LIBERO | [`OraSim/ora_libero_codec`](https://huggingface.co/OraSim/ora_libero_codec) | 96.5% |
| [`OraSim/ora_libero_lora`](https://huggingface.co/OraSim/ora_libero_lora) | LIBERO | [`OraSim/ora_libero_codec`](https://huggingface.co/OraSim/ora_libero_codec) | 95.8% |
| RoboTwin 2.0 (50 tasks) | | | coming soon |
| RoboCasa (24 tasks, Cosmos Policy protocol) | | | coming soon |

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
```

The checkpoints expect a new conversation at every step, which these evaluators do. LeRobot's `lerobot-eval` keeps one
conversation per episode, so it doesn't fit them yet.

## How we trained it

<p align="center"><img src="docs/assets/recipe.png" width="85%" alt="LIBERO success after each change"></p>

1. **A new action codec.** Ora's own codec is built for its two-arm robot, and only 63 of 100 LIBERO-Goal demos still succeed
   when replayed through it. A codec trained on LIBERO's 7-D actions (10 actions → 10 tokens) keeps 93.
2. **One step per conversation.** With Ora's 4-step history the model copies its earlier actions and ignores the images.
3. **Full fine-tune** of all 9B weights: 6,000 steps, batch 448, learning rate 2.5e-5 to 2.5e-6, then average the weights
   of steps 5,000, 5,500 and 6,000.
4. **Inference:** average 8 sampled action chunks and re-plan at every step.

```bash
torchrun --standalone --nproc-per-node=7 -m ora_ft.train benchmarks/libero/configs/full_delta7_c10_h1_aug.yaml
```

Codec training, weight averaging and the runs that didn't make it are in [benchmarks/libero](benchmarks/libero). LIBERO-MAX,
LIBERO-PRO and LIBERO-Plus are in [benchmarks/libero_max](benchmarks/libero_max).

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
