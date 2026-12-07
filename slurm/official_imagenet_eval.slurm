#!/bin/bash
# OPTIONAL - only if you have ImageNet (train/ and val/ ImageFolder) on Rivanna.
# Runs the UNMODIFIED official evaluate.py on the OFFICIAL pretrained ResNet-50
# to check the paper's headline number (73.2% top-1, README: 73.5%).
# A full 100-epoch probe on ImageNet is long; EPOCHS=10 is a reasonable partial check.
# Download the weights on a login node first:
#   wget -P official_ckpt https://dl.fbaipublicfiles.com/barlowtwins/ljng/resnet50.pth
#SBATCH -J bt_imnet_lin
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:4
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -eo pipefail
PT_VER=${PT_VER:-2.9.0}
IMAGENET=${IMAGENET:?set IMAGENET=/path/to/imagenet}
EPOCHS=${EPOCHS:-100}
module purge && module load apptainer pytorch/$PT_VER
SIF=$CONTAINERDIR/pytorch-$PT_VER.sif
nvidia-smi
cd barlowtwins
apptainer run --nv $SIF evaluate.py "$IMAGENET" ../official_ckpt/resnet50.pth \
    --lr-classifier 0.3 --epochs $EPOCHS --workers 8 --checkpoint-dir ../runs/official_imagenet_lin
