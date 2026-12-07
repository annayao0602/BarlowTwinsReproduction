#!/bin/bash
# One-time setup on a Rivanna LOGIN node (login nodes have internet; compute nodes may not).
#   cd /scratch/$USER/barlowtwins-repro && bash setup_env.sh
set -eo pipefail
cd "$(dirname "$0")"

PT_VER=${PT_VER:-2.9.0}           # pytorch >= 2.9 does not run on Rivanna's V100 nodes
DATA=${DATA:-/scratch/$USER/bt_data}

# 1) Official code, pinned to the exact commit we reproduce
if [ ! -d barlowtwins ]; then
  git clone https://github.com/facebookresearch/barlowtwins.git
fi
git -C barlowtwins checkout -q 8e8d284ca0bc02f88b92328e53f9b901e86b4a3c
echo "official repo @ $(git -C barlowtwins rev-parse --short HEAD)"

# 2) UVA's PyTorch container (do NOT load cuda/cudnn modules - they're in the container)
module purge
module load apptainer pytorch/$PT_VER
SIF=$CONTAINERDIR/pytorch-$PT_VER.sif
echo "container: $SIF"
apptainer run $SIF -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__)"

# matplotlib for the plotting script (installed to ~/.local, visible inside the container)
apptainer run $SIF -c "import matplotlib" 2>/dev/null || apptainer run $SIF -m pip install --user matplotlib

# 3) Data: CIFAR-10/100 + ImageFolder export for the official-code smoke test
#    + the official ImageNet training logs (for the paper-vs-ours loss-curve figure)
apptainer run $SIF prepare_data.py "$DATA" --imagefolder --official-logs

mkdir -p logs runs
echo "Setup done. Data in $DATA. Next: ALLOC=<your_allocation> bash submit_all.sh"
