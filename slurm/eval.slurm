#!/bin/bash
# Linear probe / fine-tune / semi-supervised evaluation (port of official evaluate.py).
#   sbatch --export=ALL,NAME=lin_barlow,CKPT=runs/barlow/resnet18.pth slurm/eval.slurm
#   sbatch --export=ALL,NAME=lin_random,CKPT=random slurm/eval.slurm
#   sbatch --export=ALL,NAME=semi1_barlow,CKPT=runs/barlow/resnet18.pth,EXTRA="--weights finetune --train-percent 1 --epochs 20 --lr-backbone 0.005 --lr-classifier 0.5 --weight-decay 0" slurm/eval.slurm
#SBATCH -J bt_eval
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail
PT_VER=${PT_VER:-2.9.0}
DATA=${DATA:-/scratch/$USER/bt_data}
NAME=${NAME:?set NAME}
CKPT=${CKPT:?set CKPT (path or 'random')}
EXTRA=${EXTRA:-}

module purge && module load apptainer pytorch/$PT_VER
SIF=$CONTAINERDIR/pytorch-$PT_VER.sif
echo "job $SLURM_JOB_ID ($NAME) on $(hostname) at $(date)"; nvidia-smi

apptainer run --nv $SIF linear_eval.py "$DATA" "$CKPT" --dataset cifar10 \
    --workers $SLURM_CPUS_PER_TASK --checkpoint-dir runs/$NAME $EXTRA
echo "finished at $(date)"
