#!/usr/bin/env bash
# LIBERO (4 suites, 40 tasks) with LeRobot's trainer and the new 7-D codec.
#   MODE=lora bash benchmarks/libero/train_lerobot.sh <run name> [extra lerobot-train arguments]
#   MODE=full ...          full fine-tune, FSDP2 over the GPUs (needs 80 GB GPUs)
# env: NGPU (all), BATCH per GPU, ACCUM, STEPS (micro batches, as LeRobot counts them), LR, SAVE, CODEC, AUG=1, RESUME=1
set -euo pipefail
source "$(dirname "$0")/../../setup/env.sh"
RUN=$1; shift
MODE=${MODE:-lora} NGPU=${NGPU:-$(nvidia-smi -L | wc -l)} BATCH=${BATCH:-16} ACCUM=${ACCUM:-1}
STEPS=${STEPS:-20000} SAVE=${SAVE:-2000} CODEC=${CODEC:-$ORA_ROOT/codecs/libero_delta7} OUT=$ORA_ROOT/runs/$RUN
LAUNCH=(torchrun --standalone --nproc-per-node="$NGPU" -m ora_ft.lerobot_train_wandb)

if [ "${RESUME:-0}" = 1 ] && [ -e "$OUT/checkpoints/last" ]; then
  exec "${LAUNCH[@]}" --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true "$@"
fi
ARGS=(--dataset.repo_id=lerobot/libero --dataset.root="$HF_LEROBOT_HOME/lerobot/libero" --dataset.video_backend=pyav
  --policy.type=ora --policy.pretrained_path=lerobot/ora --policy.action_codec="$CODEC"
  --policy.action_start_offset=0 --policy.use_relative_actions=false --policy.opening_reasoning=false
  --policy.gradient_checkpointing=true --policy.push_to_hub=false
  --batch_size="$BATCH" --accelerator.gradient_accumulation.steps="$ACCUM" --steps="$STEPS" --save_freq="$SAVE"
  --num_workers=8 --log_freq=10 --env_eval_freq=0 --seed=1000
  --trackio.enable=true --trackio.project="$WANDB_PROJECT" --trackio.run_name="$RUN" --job_name="$RUN" --output_dir="$OUT"
  --policy.scheduler_decay_steps="$STEPS")
if [ "${AUG:-0}" = 1 ]; then  # MolmoAct2's LIBERO augmentation, as its LeRobot recipe
  ARGS+=(--dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3 --dataset.image_transforms.random_order=false
    --dataset.image_transforms.tfs='{"crop":{"weight":1.0,"type":"RandomResizedCrop","kwargs":{"size":[256,256],"scale":[0.9025,0.9025],"ratio":[1.0,1.0]}},"rotation":{"weight":1.0,"type":"RandomRotation","kwargs":{"degrees":[-5.0,5.0],"interpolation":"bilinear"}},"color":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":0.2,"contrast":[0.8,1.2],"saturation":[0.8,1.2],"hue":0.05}}}')
fi
case $MODE in
lora)
  ARGS+=(--policy.dtype=bfloat16 --accelerator.mixed_precision=bf16 --peft.r=32 --peft.lora_alpha=32
    --policy.optimizer_lr="${LR:-5e-5}" --policy.scheduler_decay_lr="${LR_END:-5e-6}" --policy.scheduler_warmup_steps="${WARMUP:-500}") ;;
full)
  # float32 master weights, bf16 compute and reduction, sharded over the GPUs (as LeRobot's Cosmos3 LIBERO recipe).
  ARGS+=(--parallelism.dp_shard="$NGPU" --accelerator.fsdp.wrap_modules='["Qwen3_5DecoderLayer","Qwen3_5VisionBlock"]'
    --accelerator.fsdp.mixed_precision_policy.param_dtype=bfloat16 --accelerator.fsdp.mixed_precision_policy.reduce_dtype=bfloat16
    --accelerator.fsdp.mixed_precision_policy.cast_forward_inputs=false
    --accelerator.fsdp.ignored_modules='.*action_codec.*'
    --policy.optimizer_lr="${LR:-2.5e-5}" --policy.scheduler_decay_lr="${LR_END:-2.5e-6}" --policy.scheduler_warmup_steps="${WARMUP:-1000}") ;;
*) echo "MODE must be lora or full"; exit 1 ;;
esac
exec "${LAUNCH[@]}" "${ARGS[@]}" "$@"
