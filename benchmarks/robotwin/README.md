# RoboTwin 2.0

The released checkpoint is [`OraSim/ora_robotwin`](https://huggingface.co/OraSim/ora_robotwin), with its action codec
[`OraSim/ora_robotwin_codec`](https://huggingface.co/OraSim/ora_robotwin_codec). Write-up:
[yunbeizhang.github.io/orasim/#robotwin](https://yunbeizhang.github.io/orasim/#robotwin).

## Results

| RoboTwin 2.0, 50 tasks | Clean | Randomized | **Average** |
| --- | --- | --- | --- |
| `ora_robotwin` (full fine-tune) | 54.8 | 54.4 | **54.6** |

Success rate in %, over 1,034 clean and 2,256 randomized episodes (18 to 21 and 31 to 48 per task; 95% intervals 51.8 to 57.8 and
52.4 to 56.5). The episodes follow RoboTwin's own evaluation: seeds its scripted expert can solve (`seeds_100.json`), instructions
the model has not seen, the official step limits. This is about a third of the full protocol (100 episodes per task and scene), so a
single task's number is rough (about ±15 points at 40 episodes). Ora without fine-tuning solves 1 of 100 episodes.

Inference: at every step, 8 action chunks are drawn at temperature 1.0 and averaged, the first action is executed, and each executed
action is the mean of all earlier chunks that cover its step (`run.sh`'s default).

Per task, sorted by the mean of the two scenes:

| Task | Clean | Randomized | Task | Clean | Randomized |
| --- | --- | --- | --- | --- | --- |
| shake_bottle_horizontally | 100.0 | 95.7 | place_object_basket | 60.0 | 47.8 |
| shake_bottle | 100.0 | 93.5 | lift_pot | 42.9 | 59.6 |
| grab_roller | 100.0 | 91.3 | place_a2b_right | 61.9 | 37.0 |
| place_container_plate | 90.5 | 93.3 | place_object_scale | 55.0 | 42.2 |
| adjust_bottle | 85.7 | 91.7 | stack_blocks_two | 38.1 | 59.1 |
| pick_dual_bottles | 90.5 | 78.3 | rotate_qrcode | 42.9 | 52.2 |
| open_laptop | 81.0 | 86.4 | place_a2b_left | 42.9 | 51.1 |
| dump_bin_bigbin | 85.7 | 80.6 | move_playingcard_away | 47.6 | 44.4 |
| place_object_stand | 85.7 | 80.0 | turn_switch | 47.6 | 43.5 |
| place_bread_skillet | 81.0 | 84.8 | handover_mic | 38.1 | 51.1 |
| stack_bowls_two | 71.4 | 84.1 | place_can_basket | 33.3 | 47.8 |
| place_phone_stand | 76.2 | 76.2 | place_dual_shoes | 47.6 | 32.6 |
| click_bell | 85.7 | 64.6 | scan_object | 38.1 | 41.3 |
| press_stapler | 81.0 | 68.9 | place_fan | 20.0 | 58.7 |
| beat_block_hammer | 71.4 | 76.6 | stamp_seal | 19.0 | 45.5 |
| place_shoe | 76.2 | 65.2 | place_empty_cup | 42.9 | 20.5 |
| click_alarmclock | 71.4 | 68.8 | move_stapler_pad | 22.2 | 18.2 |
| move_can_pot | 71.4 | 68.1 | blocks_ranking_rgb | 14.3 | 19.6 |
| move_pillbottle_pad | 66.7 | 63.0 | open_microwave | 10.5 | 23.3 |
| place_cans_plasticbox | 61.9 | 63.0 | place_mouse_pad | 10.0 | 19.6 |
| place_burger_fries | 66.7 | 56.5 | handover_block | 4.8 | 23.9 |
| place_bread_basket | 57.1 | 65.2 | hanging_mug | 14.3 | 10.9 |
| pick_diverse_bottles | 66.7 | 55.3 | stack_blocks_three | 10.5 | 11.4 |
| stack_bowls_three | 70.0 | 47.7 | blocks_ranking_size | 0.0 | 8.7 |
| put_object_cabinet | 63.2 | 46.5 | put_bottles_dustbin | 0.0 | 0.0 |

## Reproduce

**Environment.** A RoboTwin 2.0 checkout with its assets and its own Python environment (`ROBOTWIN_ROOT`, `ROBOTWIN_PYTHON`), installed as
[RoboTwin 2.0](https://robotwin-platform.github.io) describes. The evaluation needs no motion
planner: the seeds that the scripted expert solves are precomputed in [`seeds_100.json`](seeds_100.json) (100 per task and scene,
found with [`find_seeds.py`](find_seeds.py) the way RoboTwin's `script/eval_policy.py` finds them; the first 20 of each are those of
`seeds_official.json`).

**Data.** [`lerobot/robotwin_unified`](https://huggingface.co/datasets/lerobot/robotwin_unified): for each of the 50 tasks, 50
demonstrations in clean scenes and 500 in randomized ones (27,500 episodes, 6.08M frames at 30 fps, 80 GB), 14 joint targets per
frame and three cameras at 640x480, resized to 320x256 for training.

```bash
bash setup/download.sh lerobot/robotwin_unified
```

**Actions and codec (`joint14`).** Per arm six joint targets, written relative to the state of the step, and the gripper (0 closed,
1 open); 5 frames per chunk, written in 10 tokens. Ours, or one trained the same way:

```bash
python -c "from huggingface_hub import snapshot_download as s; s('OraSim/ora_robotwin_codec', local_dir='$ORA_ROOT/codecs/robotwin_joint14_t10')"
python -m ora_ft.train_codec --data $HF_LEROBOT_HOME/lerobot/robotwin_unified --space joint14 --chunk 5 --tokens 10 --out $ORA_ROOT/codecs/robotwin_joint14_t10
```

To check a codec, `replay_codec.py` replays RoboTwin's own demonstrations (the per-task `aloha-agilex_clean_50` archives of
[`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0), which keep each demonstration's seed) with
their targets passed through it. Of 100 (10 tasks x 10), 94 succeed with the recorded targets, 87 through this codec and 73 through a
5-token one.

**Train.** One step per conversation, image augmentation, 1 mrad of action noise, a full fine-tune of all 9B weights for 15,000 steps
at batch 384 (48 per GPU), learning rate 2.5e-5 with 500 warm-up steps and a cosine decay to 2.5e-6. About one pass over the data; 18
hours on 8 B200 GPUs (about 4.5 s per step). The released model is the last checkpoint.

```bash
torchrun --standalone --nproc-per-node=8 -m ora_ft.train benchmarks/robotwin/configs/full_joint14_h1_aug.yaml
```

**Evaluate.** One policy server per GPU and three simulators next to it fit in 40 GB:

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin ROBOTWIN_PYTHON=/path/to/robotwin/env/bin/python
bash benchmarks/robotwin/run.sh OraSim/ora_robotwin runs/ora_robotwin_eval                      # 50 tasks x 2 scenes x 100 seeds
bash benchmarks/robotwin/run.sh OraSim/ora_robotwin runs/quick --configs demo_clean --episodes 5   # a quick look
python benchmarks/robotwin/summary.py runs/ora_robotwin_eval
```

Any number of machines can share an output folder: episodes are claimed one by one. On two machines with 7 A100s each, it plays
about 110 episodes an hour (each simulator takes about 25 minutes per episode).

## What we tried

Every comparison below is between runs played on the same episodes.

| Run | Episodes | Success | Against |
| --- | --- | --- | --- |
| Released model (full fine-tune, joint targets) | 100 (1 per task and scene) | 28 / 38 / 53 at 2k / 4k / 15k steps | |
| Full fine-tune in Ora's native action space | same 100 | 11 / 14 / 12 / 9 / 12 at 2k / 4k / 6k / 8k / 10k | at 10k vs the released model: 4 only native, 45 only joint |
| LoRA r32, joint targets | same 100 | 12 / 16 at 2k / 4k | |
| LoRA r32, Ora's native action space | same 100 | 6 at 2k | |
| Ora as released (zero-shot, native space, its own inference) | same 100 | 1 | |
| Twice as long (schedule over 30,000 steps), step 20,000 | 595 randomized | 59.5 | 56.5 for the released model; 107 vs 89 only one, p = 0.23 |
| LoRA r32, joint targets, 20,000 steps | 361 | 38.8 | |

<p align="center"><img src="../../docs/assets/robotwin_steps.svg" width="80%" alt="RoboTwin success against training steps"></p>

- **Ora's own action space does not transfer.** Ora acts in end-effector poses (per arm position, 6-D rotation and gripper, 5 steps
  per chunk) with a codec it was pretrained with. [`ora_ft/robotwin_kin.py`](../../ora_ft/robotwin_kin.py) computes the grippers'
  poses from the recorded joints (matching the simulator's own to 5 µm) and turns poses back into joints by inverse kinematics.
  The codec is not the problem: through it, 96 of 100 demonstrations still succeed (`replay_native.py`), against 92 with the recorded
  targets and 84 through our joint codec on the same demonstrations. Yet training in this space stays near 12%. Before training,
  the released model predicts about 4% of the action tokens of RoboTwin's demonstrations: its pretraining on its own robot and
  cameras gives no head start here. Configs: [`configs/full_native20_h1_aug.yaml`](configs/full_native20_h1_aug.yaml),
  [`configs/lora_native20_h1_aug.yaml`](configs/lora_native20_h1_aug.yaml); evaluate such a checkpoint with `--native`, and Ora as
  released with `SERVE="--samples 1 --execute 5 --ensemble 0"` and `--native --lag 1` (it predicts the chunk after the next).
- **Training longer does not help.** [`configs/full_joint14_h1_aug_30k.yaml`](configs/full_joint14_h1_aug_30k.yaml) spreads the
  schedule over 30,000 steps; at step 20,000 the difference to the released model is within noise.
- **LoRA falls behind** the full fine-tune at every step we compared ([`configs/lora_joint14_h1_aug.yaml`](configs/lora_joint14_h1_aug.yaml)).

## Compute

| | GPUs | Time |
| --- | --- | --- |
| Released model, 15,000 steps at batch 384 | 8 x B200 | about 18 h |
| Twice as long, stopped at 25,000 steps | 8 x B200 | about 30 h |
| Ora's native action space, 15,000 steps | 8 x B200 | about 18 h |
| LoRA r32, 20,000 steps at batch 336 (and 3,000 in native space) | 7 x A100 (40 GB) | about 45 h |
| Evaluation, more than 5,000 episodes over all runs | 2 x 7 A100 (40 GB) | about 110 episodes an hour |
