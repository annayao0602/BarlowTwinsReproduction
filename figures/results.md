# Results

## Our pretraining runs (CIFAR-10, ResNet-18)

| Method | Epochs | Final loss | kNN top-1 (%) | GPU hours |
|---|---|---|---|---|
| BT invariance-only | 300 | 7.5510 | 64.58 | 0.98 |
| BT redundancy-only | 300 | 94.2313 | 21.28 | 0.93 |
| Barlow Twins | 1000 | 201.9199 | 85.81 | 2.87 |
| Barlow Twins, full loss (300 ep) | 300 | 276.7951 | 78.85 | 0.88 |
| SimCLR (baseline) | 1000 | 2.6430 | 82.70 | 2.87 |

## Our evaluation runs

| Run | Backbone | Labels | Final top-1 | Final top-5 | Best top-1 |
|---|---|---|---|---|---|
| lin_abl_invariance_only | freeze | 100% | 70.32 | 98.51 | 70.33 |
| lin_abl_redundancy_only | freeze | 100% | 26.24 | 75.90 | 26.40 |
| lin_barlow | freeze | 100% | 87.80 | 99.59 | 88.01 |
| lin_barlow_300ep | freeze | 100% | 80.88 | 99.15 | 81.15 |
| lin_random | freeze | 100% | 34.17 | 83.55 | 34.20 |
| lin_simclr | freeze | 100% | 85.50 | 99.36 | 85.73 |
| semi10_barlow | finetune | 10% | 82.42 | 99.02 | 82.42 |
| semi1_barlow | finetune | 1% | 76.04 | 95.38 | 76.04 |
| sup_scratch | finetune | 100% | 93.77 | 99.81 | 93.83 |
| sup_scratch_10pct | finetune | 10% | 73.09 | 97.65 | 73.28 |
| sup_scratch_1pct | finetune | 1% | 34.99 | 86.23 | 35.52 |

## Reference: paper (ImageNet, ResNet-50, linear eval top-1)

| Method | Top-1 (%) |
|---|---|
| Supervised | 76.5 |
| SimCLR | 69.3 |
| MoCo v2 | 71.1 |
| SimSiam | 71.3 |
| SwAV (no multi-crop) | 71.8 |
| BYOL | 74.3 |
| Barlow Twins | 73.2 |

## Reference: paper loss ablation (300 ep, ImageNet)

| Variant | Top-1 (%) |
|---|---|
| Baseline (full loss) | 71.4 |
| Only invariance term | 57.3 |
| Only redundancy term | 0.1 |

## Reference: solo-learn CIFAR-10 (ResNet-18, 1000 ep, linear eval)

| Method | Top-1 (%) |
|---|---|
| Barlow Twins | 92.1 |
| SimCLR | 90.74 |
| BYOL | 92.58 |
| VICReg | 92.07 |
| MoCo V2+ | 92.94 |
