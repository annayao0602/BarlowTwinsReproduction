#!/bin/bash
# Self-supervised pretraining (Barlow Twins / SimCLR / ablations) on CIFAR-10.
# Configure with --export, e.g.
#   sbatch --export=ALL,NAME=barlow,METHOD=barlow slurm/pretrain.slurm
#   sbatch --export=ALL,NAME=simclr,METHOD=simclr,PROJECTOR=2048-128 slurm/pretrain.slurm
#   sbatch --export=ALL,NAME=abl_invariance_only,EXTRA="--ablation invariance_only" slurm/pretrain.slurm
# Resubmitting the same NAME resumes from runs/NAME/checkpoint.pth.
#SBATCH -J bt_pretrain
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1-12:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail
PT_VER=${PT_VER:-2.9.0}
DATA=${DATA:-/scratch/$USER/bt_data}
NAME=${NAME:-barlow}
METHOD=${METHOD:-barlow}
EPOCHS=${EPOCHS:-400}
BS=${BS:-256}
PROJECTOR=${PROJECTOR:-2048-2048-2048}
EXTRA=${EXTRA:-}

module purge && module load apptainer pytorch/$PT_VER
SIF=$CONTAINERDIR/pytorch-$PT_VER.sif
echo "job $SLURM_JOB_ID ($NAME) on $(hostname) at $(date)"; nvidia-smi

apptainer run --nv $SIF bt_pretrain.py "$DATA" --dataset cifar10 \
    --method $METHOD --epochs $EPOCHS --batch-size $BS --projector $PROJECTOR \
    --workers $SLURM_CPUS_PER_TASK --checkpoint-dir runs/$NAME $EXTRA
echo "finished at $(date)"
