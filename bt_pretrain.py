"""Barlow Twins (and SimCLR baseline) self-supervised pretraining on CIFAR.

Single-GPU adaptation of the official facebookresearch/barlowtwins main.py.
Reused UNCHANGED from the official code (imported, not copied):
    official.off_diagonal          - off-diagonal extraction for the loss
    official.LARS                  - LARS optimizer w/ bias & BN exclusion
    official.adjust_learning_rate  - 10-epoch warmup + cosine, lr scaled by bs/256
    official.GaussianBlur / Solarization - augmentations
Changes are documented inline with "MODIFICATION".

Outputs in --checkpoint-dir:
    stats.txt       per-step JSON lines (same format as the official stats.txt)
    epochs.jsonl    per-epoch: mean loss, on/off-diag terms, lr, kNN acc, time
    corr_epXXXX.npy 64x64 corner of the cross-correlation matrix C (Barlow only)
    checkpoint.pth  full resumable state (auto-resume like official)
    resnet18.pth    final backbone weights (official saves resnet50.pth)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (NUM_CLASSES, TwoViewTransform, cifar_resnet, env_report,
                    eval_transform, get_dataset, official, seed_everything)

parser = argparse.ArgumentParser(description="Barlow Twins pretraining (CIFAR, single GPU)")
parser.add_argument("data", type=Path, help="dataset root (contains cifar-10-batches-py)")
parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "fake"])
parser.add_argument("--method", default="barlow", choices=["barlow", "simclr"])
parser.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
parser.add_argument("--workers", default=8, type=int)
parser.add_argument("--epochs", default=1000, type=int)
parser.add_argument("--batch-size", default=256, type=int)
# Same names & defaults as official main.py
parser.add_argument("--learning-rate-weights", default=0.2, type=float)
parser.add_argument("--learning-rate-biases", default=0.0048, type=float)
parser.add_argument("--weight-decay", default=1e-6, type=float)
parser.add_argument("--lambd", default=0.0051, type=float, help="weight on off-diagonal terms")
parser.add_argument("--ablation", default="none", choices=["none", "invariance_only", "redundancy_only"],
                    help="paper Table 5 loss ablations (drop the off-diagonal or the on-diagonal term)")
parser.add_argument("--projector", default="2048-2048-2048", type=str,
                    help="official: 8192-8192-8192 (ResNet-50). SimCLR baseline: 2048-128")
parser.add_argument("--temperature", default=0.2, type=float, help="SimCLR NT-Xent temperature")
parser.add_argument("--blur-p", default="0.0,0.0", type=str, help="blur prob for view1,view2")
parser.add_argument("--print-freq", default=50, type=int)
parser.add_argument("--knn-every", default=5, type=int, help="kNN monitor frequency (epochs); 0=off")
parser.add_argument("--knn-k", default=200, type=int)
parser.add_argument("--knn-t", default=0.1, type=float)
parser.add_argument("--corr-epochs", default="1,10,50,100,200,400,700,1000", type=str,
                    help="epochs (1-indexed) at which to dump a snapshot of C")
parser.add_argument("--no-amp", action="store_true")
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--checkpoint-dir", default="./runs/barlow", type=Path)


def build_projector(in_dim, spec):
    # Identical construction to official BarlowTwins.__init__
    sizes = [in_dim] + list(map(int, spec.split("-")))
    layers = []
    for i in range(len(sizes) - 2):
        layers += [nn.Linear(sizes[i], sizes[i + 1], bias=False),
                   nn.BatchNorm1d(sizes[i + 1]), nn.ReLU(inplace=True)]
    layers.append(nn.Linear(sizes[-2], sizes[-1], bias=False))
    return nn.Sequential(*layers), sizes[-1]


class BarlowTwins(nn.Module):
    """Official BarlowTwins module with three MODIFICATIONS:
    1. CIFAR ResNet backbone instead of resnet50 (feature dim 512 for resnet18).
    2. all_reduce of C only when torch.distributed is initialised (single GPU here).
    3. Loss computed in fp32 outside autocast, and on/off-diag terms returned
       separately so we can log both halves of the objective.
    """

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.backbone, feat_dim = cifar_resnet(args.arch)
        self.projector, out_dim = build_projector(feat_dim, args.projector)
        self.bn = nn.BatchNorm1d(out_dim, affine=False)

    def forward(self, y1, y2):
        z1 = self.projector(self.backbone(y1))
        z2 = self.projector(self.backbone(y2))
        with torch.autocast(device_type=z1.device.type, enabled=False):
            z1, z2 = z1.float(), z2.float()
            # empirical cross-correlation matrix (same as official)
            c = self.bn(z1).T @ self.bn(z2)
            c.div_(z1.shape[0])
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(c)
            on_diag = torch.diagonal(c).add(-1).pow(2).sum()
            off_diag = official.off_diagonal(c).pow(2).sum()
            if self.args.ablation == "invariance_only":
                loss = on_diag
            elif self.args.ablation == "redundancy_only":
                loss = self.args.lambd * off_diag
            else:
                loss = on_diag + self.args.lambd * off_diag
        return loss, dict(on_diag=on_diag.detach(), off_diag=off_diag.detach()), c.detach()


class SimCLR(nn.Module):
    """Baseline (Chen et al. 2020) under the *same* backbone, augmentations,
    optimizer, schedule and epochs, so the comparison isolates the loss."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.backbone, feat_dim = cifar_resnet(args.arch)
        self.projector, _ = build_projector(feat_dim, args.projector)

    def forward(self, y1, y2):
        z = torch.cat([self.projector(self.backbone(y1)), self.projector(self.backbone(y2))])
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = F.normalize(z.float(), dim=1)
            n = z.shape[0] // 2
            sim = z @ z.T / self.args.temperature
            sim.fill_diagonal_(float("-inf"))
            targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
            loss = F.cross_entropy(sim, targets)
        return loss, {}, None


@torch.no_grad()
def knn_monitor(backbone, train_loader, test_loader, num_classes, k, t, device):
    """Weighted kNN accuracy (Wu et al. 2018) on frozen features - a cheap
    per-epoch proxy for representation quality."""
    backbone.eval()

    def feats(loader):
        fs, ls = [], []
        for x, y in loader:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                f = backbone(x.to(device, non_blocking=True))
            fs.append(F.normalize(f.float(), dim=1))
            ls.append(y.to(device))
        return torch.cat(fs), torch.cat(ls)

    bank, bank_y = feats(train_loader)
    correct = total = 0
    for x, y in test_loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            f = backbone(x.to(device, non_blocking=True))
        f = F.normalize(f.float(), dim=1)
        y = y.to(device)
        sim, idx = (f @ bank.T).topk(min(k, bank.shape[0]), dim=1)
        w = (sim / t).exp()
        scores = torch.zeros(f.shape[0], num_classes, device=device)
        scores.scatter_add_(1, bank_y[idx], w)
        correct += (scores.argmax(1) == y).sum().item()
        total += y.numel()
    backbone.train()
    return 100.0 * correct / total


def main():
    args = parser.parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stats_file = open(args.checkpoint_dir / "stats.txt", "a", buffering=1)
    epoch_file = open(args.checkpoint_dir / "epochs.jsonl", "a", buffering=1)

    def log(obj, f):
        s = json.dumps(obj)
        print(s, flush=True)
        print(s, file=f)

    print(" ".join(sys.argv))
    print(" ".join(sys.argv), file=stats_file)
    print(env_report(), flush=True)
    (args.checkpoint_dir / "args.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    torch.backends.cudnn.benchmark = True
    model = (BarlowTwins if args.method == "barlow" else SimCLR)(args).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.method} | backbone {args.arch} | projector {args.projector} | "
          f"{n_params / 1e6:.2f}M params", flush=True)

    # Parameter split + optimizer: identical to official main_worker
    param_weights = [p for p in model.parameters() if p.ndim != 1]
    param_biases = [p for p in model.parameters() if p.ndim == 1]
    optimizer = official.LARS([{"params": param_weights}, {"params": param_biases}], lr=0,
                              weight_decay=args.weight_decay, weight_decay_filter=True,
                              lars_adaptation_filter=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    ckpt_path = args.checkpoint_dir / "checkpoint.pth"
    if ckpt_path.is_file():  # auto-resume, like official
        ckpt = torch.load(ckpt_path, map_location="cpu")
        start_epoch = ckpt["epoch"]
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        print(f"resumed from epoch {start_epoch}", flush=True)

    blur = tuple(float(v) for v in args.blur_p.split(","))
    dataset = get_dataset(args.dataset, args.data, True, TwoViewTransform(args.dataset, blur))
    # MODIFICATION: drop_last=True so every step uses the full batch for C's statistics
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    knn_kw = dict(batch_size=512, num_workers=args.workers, pin_memory=True)
    knn_train = torch.utils.data.DataLoader(
        get_dataset(args.dataset, args.data, True, eval_transform(args.dataset)), **knn_kw)
    knn_test = torch.utils.data.DataLoader(
        get_dataset(args.dataset, args.data, False, eval_transform(args.dataset)), **knn_kw)
    num_classes = NUM_CLASSES[args.dataset]
    corr_epochs = {int(e) for e in args.corr_epochs.split(",") if e} | {args.epochs}

    print(f"train images {len(dataset)} | steps/epoch {len(loader)} | "
          f"effective lr_weights {args.batch_size / 256 * args.learning_rate_weights:.4f}", flush=True)

    start_time = time.time()
    model.train()
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        sums = dict(loss=0.0, on_diag=0.0, off_diag=0.0)
        diag_abs = off_abs = 0.0
        last_c = None
        for step, ((y1, y2), _) in enumerate(loader, start=epoch * len(loader)):
            y1 = y1.to(device, non_blocking=True)
            y2 = y2.to(device, non_blocking=True)
            official.adjust_learning_rate(args, optimizer, loader, step)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss, parts, c = model(y1, y2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            sums["loss"] += loss.item()
            for k, v in parts.items():
                sums[k] += v.item()
            if c is not None:
                diag_abs += torch.diagonal(c).mean().item()
                off_abs += official.off_diagonal(c).abs().mean().item()
                last_c = c
            if step % args.print_freq == 0:
                log(dict(epoch=epoch, step=step, lr_weights=optimizer.param_groups[0]["lr"],
                         lr_biases=optimizer.param_groups[1]["lr"], loss=loss.item(),
                         time=int(time.time() - start_time)), stats_file)

        n = len(loader)
        rec = dict(epoch=epoch + 1, steps_per_epoch=n, loss=sums["loss"] / n,
                   lr_weights=optimizer.param_groups[0]["lr"],
                   epoch_time=round(time.time() - t0, 1), time=int(time.time() - start_time))
        if args.method == "barlow":
            rec.update(on_diag=sums["on_diag"] / n, off_diag=sums["off_diag"] / n,
                       mean_diag_C=diag_abs / n, mean_abs_offdiag_C=off_abs / n)
        if args.knn_every and ((epoch + 1) % args.knn_every == 0 or epoch + 1 == args.epochs or epoch == 0):
            rec["knn_acc"] = knn_monitor(model.backbone, knn_train, knn_test, num_classes,
                                         args.knn_k, args.knn_t, device)
        if device.type == "cuda":
            rec["max_mem_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        log(rec, epoch_file)

        if last_c is not None and (epoch + 1) in corr_epochs:
            np.save(args.checkpoint_dir / f"corr_ep{epoch + 1:04d}.npy", last_c[:64, :64].cpu().numpy())

        torch.save(dict(epoch=epoch + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scaler=scaler.state_dict()), ckpt_path)

    torch.save(model.backbone.state_dict(), args.checkpoint_dir / f"{args.arch}.pth")
    print(f"done. total time {(time.time() - start_time) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
