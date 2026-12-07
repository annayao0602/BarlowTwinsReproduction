#!/bin/bash
# Submit the whole experiment grid with job dependencies.
#   ALLOC=my_allocation bash submit_all.sh
#   ALLOC=my_allocation EPOCHS=1000 bash submit_all.sh      # paper-length run
# Find your allocation name with:  allocations
set -eo pipefail
cd "$(dirname "$0")"
ALLOC=${ALLOC:?set ALLOC=<your Rivanna allocation>}
EPOCHS=${EPOCHS:-400}          # main runs (Barlow Twins + SimCLR)
ABL_EPOCHS=${ABL_EPOCHS:-200}  # loss ablations (paper used a shorter schedule too)
CK=runs/barlow/resnet18.pth
mkdir -p logs runs

sub() { sbatch -A "$ALLOC" --parsable "$@"; }

# 0) execution evidence for the unmodified official code
sub slurm/official_smoke.slurm >/dev/null

# 1) pretraining: Barlow Twins, SimCLR baseline, two loss ablations
BT=$(sub -J pt_barlow --export=ALL,NAME=barlow,METHOD=barlow,EPOCHS=$EPOCHS slurm/pretrain.slurm)
SC=$(sub -J pt_simclr --export=ALL,NAME=simclr,METHOD=simclr,PROJECTOR=2048-128,EPOCHS=$EPOCHS slurm/pretrain.slurm)
BTS=$(sub -J pt_barlow_short --export=ALL,NAME=barlow_${ABL_EPOCHS}ep,METHOD=barlow,EPOCHS=$ABL_EPOCHS slurm/pretrain.slurm)
AI=$(sub -J pt_abl_inv --export=ALL,NAME=abl_invariance_only,EPOCHS=$ABL_EPOCHS,EXTRA="--ablation invariance_only" slurm/pretrain.slurm)
AR=$(sub -J pt_abl_red --export=ALL,NAME=abl_redundancy_only,EPOCHS=$ABL_EPOCHS,EXTRA="--ablation redundancy_only" slurm/pretrain.slurm)

# 2) evaluation (each starts only after its pretraining job succeeds)
sub -J ev_random --export=ALL,NAME=lin_random,CKPT=random slurm/eval.slurm >/dev/null
sub -J ev_sup --export=ALL,NAME=sup_scratch,CKPT=random,EXTRA="--weights finetune --lr-backbone 0.1 --lr-classifier 0.1 --weight-decay 5e-4" slurm/eval.slurm >/dev/null
sub -J ev_barlow -d afterok:$BT --export=ALL,NAME=lin_barlow,CKPT=$CK slurm/eval.slurm >/dev/null
sub -J ev_simclr -d afterok:$SC --export=ALL,NAME=lin_simclr,CKPT=runs/simclr/resnet18.pth slurm/eval.slurm >/dev/null
sub -J ev_bts -d afterok:$BTS --export=ALL,NAME=lin_barlow_${ABL_EPOCHS}ep,CKPT=runs/barlow_${ABL_EPOCHS}ep/resnet18.pth slurm/eval.slurm >/dev/null
sub -J ev_abl_inv -d afterok:$AI --export=ALL,NAME=lin_abl_invariance_only,CKPT=runs/abl_invariance_only/resnet18.pth slurm/eval.slurm >/dev/null
sub -J ev_abl_red -d afterok:$AR --export=ALL,NAME=lin_abl_redundancy_only,CKPT=runs/abl_redundancy_only/resnet18.pth slurm/eval.slurm >/dev/null

# 3) semi-supervised (paper Table 2 analogue): 1% / 10% labels, BT vs. supervised scratch
SEMI="--weights finetune --epochs 20 --lr-backbone 0.005 --lr-classifier 0.5 --weight-decay 0"
for P in 1 10; do
  sub -J ev_semi${P} -d afterok:$BT --export=ALL,NAME=semi${P}_barlow,CKPT=$CK,EXTRA="$SEMI --train-percent $P" slurm/eval.slurm >/dev/null
  sub -J ev_sup${P} --export=ALL,NAME=sup_scratch_${P}pct,CKPT=random,EXTRA="--weights finetune --train-percent $P --lr-backbone 0.1 --lr-classifier 0.1 --weight-decay 5e-4" slurm/eval.slurm >/dev/null
done

echo "submitted. watch with:  squeue -u $USER   |   tail -f logs/pt_barlow-*.out"
