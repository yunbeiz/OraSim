#!/bin/bash
# Training on several nodes of a Slurm cluster (written for NERSC Perlmutter): one torchrun per node, 4 GPUs each.
#   cd $REPO && sbatch -A <account> -C "gpu&hbm80g" -q preempt -N 2 -t 24:00:00 --requeue -J <name> \
#       tools/slurm_train.sh <config.yaml> name=<name> [key=value ...]
# A requeued or resubmitted job continues from the run's last checkpoint (ora_ft.train resumes by itself).
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --open-mode=append
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source setup/env.sh
NAME=$(printf '%s\n' "$@" | sed -n 's/^name=//p'); NAME=${NAME:-$SLURM_JOB_NAME}
# NCCL over the Slingshot network: NERSC's libfabric plugin, used by the NCCL that comes with PyTorch's wheel
export LD_LIBRARY_PATH=/global/common/software/nersc9/nccl/2.24.3/plugin/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NCCL_NET="AWS Libfabric" NCCL_SOCKET_IFNAME=hsn NCCL_NET_GDR_LEVEL=PHB FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_THRESHOLD=0
MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
echo "$(date -u +%FT%TZ) slurm job $SLURM_JOB_ID on $SLURM_JOB_NODELIST (restart ${SLURM_RESTART_COUNT:-0}) commit $(git rev-parse --short HEAD)" >> "$ORA_ROOT/logs/$NAME.events"
srun --kill-on-bad-exit=1 bash -c "torchrun --nnodes=$SLURM_NNODES --nproc-per-node=4 --rdzv-backend=c10d --rdzv-endpoint=$MASTER:29511 \
    --rdzv-id=$SLURM_JOB_ID -m ora_ft.train $*" >> "$ORA_ROOT/logs/$NAME.log" 2>&1
echo "$(date -u +%FT%TZ) slurm job $SLURM_JOB_ID finished" >> "$ORA_ROOT/logs/$NAME.events"
