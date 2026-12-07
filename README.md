# Barlow Twins reproduction on Rivanna

Reproduces **Barlow Twins: Self-Supervised Learning via Redundancy Reduction**
(Zbontar, Jing, Misra, LeCun, Deny, ICML 2021) using the official code,
<https://github.com/facebookresearch/barlowtwins>, pinned to commit `8e8d284`.

The paper's headline run (ResNet-50, ImageNet, 1000 epochs, batch 2048) took
~124 h on 32 V100s. That isn't feasible for a course project, so we:

1. **Run the official `main.py` unmodified** for a few epochs, as evidence that the original code executes (`slurm/official_smoke.slurm`).
2. **Reproduce the method at CIFAR-10 scale** on one GPU. The core pieces are *imported from the official files* (not copied): the loss helper, LARS, the LR schedule, the augmentations, and the eval utilities.
3. **Compare against baselines under identical conditions:** SimCLR, random init, supervised, and the paper's own loss ablations.
4. **Compare with published numbers:** paper Table 1/2/5, plus solo-learn's CIFAR-10 benchmark for the same backbone.

---

## 1. Layout

```
barlowtwins-repro/
├── barlowtwins/            official repo (cloned by setup_env.sh, pinned commit)
├── common.py               imports official main.py/evaluate.py; CIFAR ResNet; data + transforms
├── bt_pretrain.py          pretraining: Barlow Twins | SimCLR | loss ablations
├── linear_eval.py          port of official evaluate.py (freeze / finetune / 1% / 10%)
├── prepare_data.py         CIFAR download, ImageFolder export, official logs download
├── plot_results.py         all figures + results.md comparison table
├── setup_env.sh            one-time setup (login node)
├── submit_all.sh           submits the whole grid with job dependencies
└── slurm/
    ├── official_smoke.slurm          unmodified official main.py
    ├── pretrain.slurm                parameterised pretraining job
    ├── eval.slurm                    parameterised evaluation job
    └── official_imagenet_eval.slurm  OPTIONAL: official evaluate.py on official ResNet-50 (needs ImageNet)
```

## 2. Running on Rivanna

```bash
cd /scratch/$USER
# copy this folder here, then:
cd barlowtwins-repro
bash setup_env.sh                       
allocations                             # shows your allocation name
ALLOC=<your_allocation> bash submit_all.sh            # default 400 epochs
ALLOC=<your_allocation> EPOCHS=1000 bash submit_all.sh

squeue -u $USER                          
tail -f logs/pt_barlow-*.out            
```

When everything has finished:

```bash
module load apptainer pytorch/2.7.0
apptainer run $CONTAINERDIR/pytorch-2.7.0.sif plot_results.py --runs runs --out figures
```

**Notes**
- Pretraining checkpoints every epoch. If a job hits its time limit, `sbatch` the same command again and it resumes.
- `/scratch` is purged of files untouched for 90 days. Copy `runs/`, `logs/` and `figures/` somewhere permanent when you're done.
- Before launching the full grid, a quick test: `sbatch -A $ALLOC --export=ALL,NAME=test,EPOCHS=2 slurm/pretrain.slurm`. Check `epoch_time` in the log to estimate how long the full run will take.

## 3. Experiment grid (what `submit_all.sh` launches)

| Job | Purpose | Rubric item |
|---|---|---|
| `official_smoke` | unmodified official `main.py`, 3 epochs, ResNet-50, 224px | code actually run, terminal output |
| `pt_barlow` | Barlow Twins, ResNet-18, `EPOCHS` | convergence curve, main result |
| `pt_simclr` | SimCLR, identical setup, only the loss differs | benchmark comparison |
| `pt_barlow_short`, `pt_abl_inv`, `pt_abl_red` | paper Table 5 ablation at `ABL_EPOCHS` | implementation insight |
| `ev_barlow`, `ev_simclr`, `ev_abl_*` | linear probe (frozen backbone, 100 ep) | paper-style evaluation |
| `ev_random` | linear probe on a random-init backbone | lower bound |
| `ev_sup` | supervised ResNet-18 from scratch | upper bound (paper's "Supervised" row) |
| `ev_semi1/10`, `ev_sup1/10` | 1% / 10% labels, fine-tune vs. scratch | paper Table 2 analogue |

## 4. Outputs → presentation evidence

Each run directory `runs/<name>/` contains:
- `stats.txt`: per-step JSON (`epoch, step, lr_weights, lr_biases, loss, time`), **the same format as the official logs**
- `epochs.jsonl`: per-epoch mean loss, invariance and redundancy terms, mean diag(C), mean |off-diag(C)|, kNN accuracy, epoch time, GPU memory
- `corr_ep*.npy`: snapshots of the cross-correlation matrix C
- `args.json`, plus `final.json` for eval runs
- `logs/<job>-<id>.out`: full terminal output, including `nvidia-smi`, torch/GPU versions and the official commit hash

Figures from `plot_results.py`:

| Figure | Shows |
|---|---|
| `fig1_barlow_convergence.png` | loss vs. epoch (per-step + epoch mean), the two loss terms separately, LR schedule (warm-up + cosine) |
| `fig2_pretraining_comparison.png` | kNN accuracy vs. epoch and normalised loss: Barlow Twins vs. SimCLR |
| `fig3_crosscorr_matrix.png` | C moving toward the identity matrix over training (the paper's Fig. 1 idea) |
| `fig4_linear_eval.png` | linear-probe loss and test-accuracy curves: BT vs. SimCLR vs. random vs. supervised |
| `fig5_official_vs_ours.png` | official ImageNet training-loss curve (from the authors' released `stats.txt`) beside ours |
| `fig6_ablation_pretraining.png`, `fig7_ablation_linear_eval.png` | loss ablation curves |
| `results.md` | every final number, plus the reference tables from the paper and solo-learn |

## 5. Code walkthrough (core modules of the official repo)

Line numbers refer to official `main.py` @ `8e8d284`.

1. **`Transform` (L290–326).** Each image produces two views from *asymmetric* pipelines. Both use RandomResizedCrop, flip, ColorJitter (p=0.8) and grayscale (p=0.2). View 1 is always blurred and never solarised; view 2 is blurred with p=0.1 and solarised with p=0.2.
2. **`BarlowTwins` (L187–221).**
   - Backbone: ResNet-50 with `fc` removed (2048-d output).
   - Projector: 3-layer MLP (8192-8192-8192), with BN + ReLU after the first two layers.
   - `self.bn`: a non-affine BatchNorm that standardises each embedding dimension over the batch.
   - `forward`: computes `c = bn(z1).T @ bn(z2) / N`, the D×D **cross-correlation matrix**. It then `all_reduce`s `c` across GPUs, so C is computed over the global batch.
   - Loss = **invariance term** Σᵢ(1−Cᵢᵢ)² (makes the twin embeddings agree) + λ · **redundancy-reduction term** Σᵢ≠ⱼ Cᵢⱼ² (decorrelates the dimensions, which prevents collapse).
   - There are no negatives, no momentum encoder, no predictor and no stop-gradient.
3. **`off_diagonal` (L180–184).** A reshape trick to pull out the off-diagonal entries without a mask: flatten, drop the last element, view as (n−1)×(n+1), and drop the first column.
4. **`LARS` (L224–263).** Layer-wise adaptive rate scaling: each layer's update is rescaled by η‖w‖/‖g‖. Biases and BN parameters (`ndim == 1`) are excluded from both weight decay and LARS adaptation (`weight_decay_filter`, `lars_adaptation_filter`).
5. **`adjust_learning_rate` (L155–168).** LR is scaled by batch_size/256, with 10 epochs of linear warm-up, then a cosine decay down to 0.001× the base LR. Weights and biases get separate base LRs (0.2 vs 0.0048).
6. **Training loop (L121–148).** Uses fp16 AMP with GradScaler, logs JSON every `print_freq` steps, checkpoints every epoch and resumes automatically.
7. **`evaluate.py`.** Linear probe on a frozen ResNet: SGD, lr 0.3, cosine schedule, 100 epochs, with a sanity check that the frozen weights never change. Semi-supervised mode fine-tunes on SimCLR's 1%/10% ImageNet subsets.

## 6. Implementation details

| Setting | Paper / official (ImageNet) | Ours (CIFAR-10) |
|---|---|---|
| Backbone | ResNet-50 (2048-d) | ResNet-18, 3×3 stem, no max-pool (512-d) |
| Projector | 8192-8192-8192 | 2048-2048-2048 |
| λ (off-diagonal weight) | 0.0051 | 0.0051 |
| Optimizer | LARS, lr 0.2 (w) / 0.0048 (b) × bs/256 | same (official class + schedule) |
| Weight decay | code default 1e-6 (paper text says 1.5e-6) | 1e-6 |
| Warm-up / schedule | 10 ep linear, then cosine to 0.001× | same |
| Batch size | 2048 (32 GPUs) | 256 (1 GPU; paper says BT is robust down to 256) |
| Epochs | 1000 | 400 default (1000 optional) |
| Crop | 224, RandomResizedCrop | 32, RandomResizedCrop(scale 0.08–1) |
| Blur | p=1.0 / 0.1 | off (as in solo-learn for CIFAR) |
| Solarize | p=0 / 0.2 | p=0 / 0.2 |
| Precision | fp16 AMP | fp16 AMP; loss computed in fp32 |
| Linear eval | 100 ep, SGD lr 0.3, cosine, bs 256 | same |
| Hardware | 32× V100, ~124 h | 1× A100 |

**Modifications we made** (all marked `MODIFICATION` in the code):
1. Backbone and stem adapted for 32×32 inputs.
2. Augmentations at 32px with blur disabled.
3. Single-GPU: `all_reduce` runs only if distributed training is initialised.
4. The C matrix and loss are computed in fp32, and the two loss terms are returned separately for logging.
5. `drop_last=True`, so every step uses a full batch to estimate C.
6. Extra logging: per-epoch kNN monitor and C snapshots.
7. Added a `--ablation` flag (paper Table 5) and a SimCLR baseline sharing everything except the loss.

There is also one launch detail for the official smoke test: `SLURM_JOB_ID` is unset so that `main.py` takes its single-node branch. Its multi-node branch calls `scontrol`, which isn't available inside the container.

**Discrepancies worth mentioning when comparing with the paper:**
- The official README reports 73.5% top-1, while the paper reports 73.2%.
- The README says training takes ~7 days on 16 V100s, while the paper says ~124 h on 32 V100s.
- The code's default weight decay (1e-6) differs from the paper text (1.5e-6).

## 7. Reference numbers for the comparison slide

**Paper, Table 1** (ImageNet linear eval, ResNet-50, top-1 %):

| Method | Top-1 (%) |
|---|---|
| Supervised | 76.5 |
| SimCLR | 69.3 |
| MoCo v2 | 71.1 |
| SimSiam | 71.3 |
| SwAV (no multi-crop) | 71.8 |
| BYOL | 74.3 |
| **Barlow Twins** | **73.2** (top-5: 91.0) |

**Paper, Table 2** (semi-supervised, top-1 %, 1% / 10% labels):

| Method | 1% labels | 10% labels |
|---|---|---|
| Supervised | 25.4 | 56.4 |
| SimCLR | 48.3 | 65.6 |
| BYOL | 53.2 | 68.8 |
| SwAV | 53.9 | 70.2 |
| **Barlow Twins** | **55.0** | **69.7** |

**Paper, Table 5** (loss ablation, 300 epochs, top-1 %):

| Loss variant | Top-1 (%) |
|---|---|
| Full loss | 71.4 |
| Invariance term only | 57.3 |
| Redundancy term only | 0.1 |

**solo-learn** (CIFAR-10, ResNet-18, 1000 epochs, linear eval, top-1 %), the closest public benchmark to our setup:

| Method | Top-1 (%) |
|---|---|
| Barlow Twins | 92.10 |
| SimCLR | 90.74 |
| BYOL | 92.58 |
| VICReg | 92.07 |
| MoCo V2+ | 92.94 |


