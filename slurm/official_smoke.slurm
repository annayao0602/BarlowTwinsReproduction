#!/bin/bash
# Run the UNMODIFIED official main.py (ResNet-50, 8192-8192-8192 projector,
# LARS, 224px augmentations) for a few epochs on CIFAR-10 exported as an
# ImageFolder. Purpose: execution evidence that the official repo runs as-is.
#SBATCH -J bt_official
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail
PT_VER=${PT_VER:-2.9.0}
DATA=${DATA:-/scratch/$USER/bt_data}
EPOCHS=${EPOCHS:-3}
module purge && module load apptainer pytorch/$PT_VER
SIF=$CONTAINERDIR/pytorch-$PT_VER.sif
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"; nvidia-smi

# Launch note (not a code change): main.py takes its multi-node branch when
# SLURM_JOB_ID is set and calls `scontrol`, which doesn't exist inside the
# container. Unsetting it selects the official single-node path instead.
cd barlowtwins
env -u SLURM_JOB_ID apptainer run --nv $SIF main.py "$DATA/cifar10_imagefolder" \
    --epochs $EPOCHS --batch-size 128 --workers 8 --print-freq 20 \
    --checkpoint-dir ../runs/official_smoke
echo "finished at $(date)"
