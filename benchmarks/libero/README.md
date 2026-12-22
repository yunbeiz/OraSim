# LIBERO

Data: [lerobot/libero](https://huggingface.co/datasets/lerobot/libero), all four suites together (40 tasks, 1,693 episodes, 273,465 frames), two
256x256 cameras, 8-D state, 7-D actions. Protocol: 50 fixed initial states per task, 2,000 episodes, step limits 220 / 280 / 300 / 520
(Spatial / Object / Goal / LIBERO-10).

Released: [`OraSim/ora_libero`](https://huggingface.co/OraSim/ora_libero), config [`configs/full_delta7_c10_h1_aug.yaml`](configs/full_delta7_c10_h1_aug.yaml),
weights of steps 5,000, 5,500 and 6,000 averaged.

| Spatial | Object | Goal | LIBERO-10 | Average |
| --- | --- | --- | --- | --- |
| 97.6 | 99.6 | 96.4 | 92.4 | **96.5** |

The weakest tasks are LIBERO-10 task 8 (35 / 50) and task 6 (42 / 50), and Goal task 3 (43 / 50).

## Action codec

Ora writes each chunk of actions as tokens of a learned codec. The released codec covers two arms at once; LIBERO has one.

| Codec | Position error p50 / p90 | Wrong gripper | Demonstrations solved when replayed through the codec (LIBERO-Goal, 100) |
| --- | --- | --- | --- |
| none (recorded actions) | | | 94 |
| 7-D codec, 5 actions in 5 tokens (`libero_delta7`) | 1.7 / 3.5 mm | 0.02% | 93 |
| 7-D codec, 10 actions in 10 tokens (`libero_delta7_c10t10`, released) | 1.5 / 3.1 mm | 0.02% | 93 |
| Ora's released codec, Franka in the left arm's slot | 6.0 / 14.4 mm | 1.8% | 63 |

```bash
python -m ora_ft.train_codec --data $HF_LEROBOT_HOME/lerobot/libero --out $ORA_ROOT/codecs/libero_delta7_c10t10 --chunk 10 --tokens 10
python benchmarks/libero/replay_codec.py --demos $ORA_ROOT/demos/libero_goal --suite libero_goal --per-task 10
```

The codec folder is a LeRobot `ora_fsq` codec (`config.json` and `model.safetensors`), the form `--policy.action_codec` loads.

## Training

```bash
torchrun --standalone --nproc-per-node=7 -m ora_ft.train benchmarks/libero/configs/full_delta7_c10_h1_aug.yaml   # this repository's trainer
MODE=lora bash benchmarks/libero/train_lerobot.sh my_run                                                       # LeRobot's trainer
```

Both train LeRobot's `OraPolicy` (same conversation layout, attention rule and loss) and write LeRobot checkpoints. `ora_ft.train`
adds YAML configs, LoRA (DDP) or a full fine-tune (FSDP2), a held-out validation loss, image augmentation and automatic
continuation. The full fine-tune needs 80 GB GPUs.

### One step per conversation

Ora is trained on windows of 4 consecutive steps in one conversation. On LIBERO's smooth demonstrations the model then learns
to continue the actions it wrote before and hardly looks at the images: its error on the demonstrations is 0.04 with the previous
steps in the conversation and 0.08 to 0.15 without them, and in closed loop it drifts away. With `n_history_steps: 1`, every step
is a conversation of its own: task and current observation in, one action chunk out.

| Run | History | Step | Spatial | Object | Goal | LIBERO-10 | Average |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LoRA r32, lr 2e-4 | 4 steps | 1,000 | 12 | 2 | 4 | 0 | 4.5 |
| LoRA r32, lr 2e-4 | none | 1,000 | 80 | 92 | 76 | 36 | 71.0 |

50 episodes per suite. Such a checkpoint has to start a new conversation at every step. `ora_ft`'s evaluators do this by themselves
(`n_history_steps` is in the checkpoint's config); LeRobot's `OraPolicy` keeps the conversation going.

### What else mattered

| Change | Before | After | Episodes |
| --- | --- | --- | --- |
| Average 8 chunks drawn at temperature 1.0 instead of one (full fine-tune, step 3,000) | 83.5 | 92.2 | 400 |
| Re-plan at every step instead of every second step (full fine-tune, step 4,000) | 91.5 | 94.0 | 200 (the same) |
| 10-step codec instead of 5-step (full fine-tune, cool-down and weight average) | 92.2 | 96.5 | 2,000 |
| LoRA r32 instead of a full fine-tune (10-step codec, 6,000 steps) | 96.5 | 95.8 | 2,000 |

Discrete action tokens make the model memorize: a 0.25 mm change of the actions changes most codes, so train loss falls while
validation loss rises after about 1,000 steps. Averaging several sampled chunks smooths this out at inference. Adding noise to
actions and states during training did not help, and a coarse-to-fine codec lost too much accuracy (83 of 100 replayed
demonstrations).

## Evaluation

```bash
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i python -m ora_ft.eval_libero --ckpt OraSim/ora_libero --out runs/eval --episodes 50 --shard $i/8 \
    --samples 8 --temperature 1.0 --adaptive 0 --execute 1 --ensemble 0 &
done; wait
python -m ora_ft.eval_summary runs/eval
```

`--video N` saves the first N episodes of each task. LIBERO-MAX, LIBERO-PRO and LIBERO-Plus: [../libero_max](../libero_max).
