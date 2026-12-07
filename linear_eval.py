"""Linear evaluation / fine-tuning / semi-supervised eval on CIFAR.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import (NUM_CLASSES, cifar_resnet, dataset_targets, env_report, eval_transform,
                    get_dataset, linear_train_transform, official_eval, seed_everything)

parser = argparse.ArgumentParser(description="Evaluate ResNet features on CIFAR")
parser.add_argument("data", type=Path)
parser.add_argument("pretrained", type=str, help="path to backbone .pth, or 'random'")
parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "fake"])
parser.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
parser.add_argument("--weights", default="freeze", choices=("finetune", "freeze"))
parser.add_argument("--train-percent", default=100, type=int, choices=(100, 10, 1))
parser.add_argument("--workers", default=8, type=int)
parser.add_argument("--epochs", default=100, type=int)
parser.add_argument("--batch-size", default=256, type=int)
parser.add_argument("--lr-backbone", default=0.0, type=float)
parser.add_argument("--lr-classifier", default=0.3, type=float)
parser.add_argument("--weight-decay", default=1e-6, type=float)
parser.add_argument("--print-freq", default=100, type=int)
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--checkpoint-dir", default="./runs/lincls", type=Path)


def balanced_subset(targets, percent, seed):
    """Class-balanced label subset (CIFAR analogue of SimCLR's 1%/10% ImageNet lists)."""
    rng = np.random.RandomState(seed)
    targets = np.asarray(targets)
    idx = []
    for c in np.unique(targets):
        cls_idx = np.where(targets == c)[0]
        idx += rng.choice(cls_idx, max(1, len(cls_idx) * percent // 100), replace=False).tolist()
    return sorted(idx)


def main():
    args = parser.parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stats_file = open(args.checkpoint_dir / "stats.txt", "a", buffering=1)
    epoch_file = open(args.checkpoint_dir / "epochs.jsonl", "a", buffering=1)

    def log(obj, f):
        s = json.dumps(obj)
        print(s, flush=True)
        print(s, file=f)

    print(" ".join(sys.argv)); print(" ".join(sys.argv), file=stats_file)
    print(env_report(), flush=True)

    backbone, feat_dim = cifar_resnet(args.arch)
    if args.pretrained != "random":
        sd = torch.load(args.pretrained, map_location="cpu")
        backbone.load_state_dict(sd, strict=True)
        print(f"loaded backbone from {args.pretrained}", flush=True)
    model = nn.Sequential()
    model.add_module("backbone", backbone)
    model.add_module("fc", nn.Linear(feat_dim, NUM_CLASSES[args.dataset]))
    model.fc.weight.data.normal_(mean=0.0, std=0.01)  # same init as official
    model.fc.bias.data.zero_()
    if args.weights == "freeze":
        model.backbone.requires_grad_(False)
        reference = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    model.to(device)

    param_groups = [dict(params=model.fc.parameters(), lr=args.lr_classifier)]
    if args.weights == "finetune":
        param_groups.append(dict(params=model.backbone.parameters(), lr=args.lr_backbone))
    optimizer = torch.optim.SGD(param_groups, 0, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    criterion = nn.CrossEntropyLoss()

    train_ds = get_dataset(args.dataset, args.data, True, linear_train_transform(args.dataset))
    val_ds = get_dataset(args.dataset, args.data, False, eval_transform(args.dataset))
    if args.train_percent < 100:
        idx = balanced_subset(dataset_targets(train_ds), args.train_percent, args.seed)
        (args.checkpoint_dir / "subset_indices.json").write_text(json.dumps(idx))
        train_ds = torch.utils.data.Subset(train_ds, idx)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
              persistent_workers=args.workers > 0)
    train_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, **kw)
    val_loader = torch.utils.data.DataLoader(val_ds, **kw)
    print(f"labelled train images: {len(train_ds)} | val images: {len(val_ds)}", flush=True)

    best = dict(acc1=0.0, acc5=0.0)
    start = time.time()
    for epoch in range(args.epochs):
        # freeze -> backbone in eval mode (BN stats fixed), exactly like official
        model.train() if args.weights == "finetune" else model.eval()
        tl = official_eval.AverageMeter("loss"); ta = official_eval.AverageMeter("acc")
        for step, (x, y) in enumerate(train_loader, start=epoch * len(train_loader)):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            tl.update(loss.item(), x.size(0))
            ta.update(official_eval.accuracy(out, y)[0].item(), x.size(0))
            if step % args.print_freq == 0:
                pg = optimizer.param_groups
                log(dict(epoch=epoch, step=step, lr_classifier=pg[0]["lr"],
                         lr_backbone=pg[1]["lr"] if len(pg) == 2 else 0, loss=loss.item(),
                         time=int(time.time() - start)), stats_file)

        model.eval()
        top1 = official_eval.AverageMeter("Acc@1"); top5 = official_eval.AverageMeter("Acc@5")
        vl = official_eval.AverageMeter("val_loss")
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                out = model(x)
                a1, a5 = official_eval.accuracy(out, y, topk=(1, 5))
                top1.update(a1[0].item(), x.size(0)); top5.update(a5[0].item(), x.size(0))
                vl.update(criterion(out, y).item(), x.size(0))
        best["acc1"] = max(best["acc1"], top1.avg); best["acc5"] = max(best["acc5"], top5.avg)
        log(dict(epoch=epoch + 1, train_loss=tl.avg, train_acc1=ta.avg, val_loss=vl.avg,
                 acc1=top1.avg, acc5=top5.avg, best_acc1=best["acc1"], best_acc5=best["acc5"],
                 time=int(time.time() - start)), epoch_file)
        scheduler.step()

    if args.weights == "freeze":  # official sanity check: frozen backbone must be untouched
        for k, v in model.backbone.state_dict().items():
            assert torch.equal(v.cpu(), reference[k]), k
        print("sanity check passed: backbone weights unchanged during linear probe", flush=True)

    if args.weights == "freeze":
        torch.save(model.fc.state_dict(), args.checkpoint_dir / "classifier.pth")
    else:
        torch.save(model.state_dict(), args.checkpoint_dir / "model.pth")

    final = dict(pretrained=args.pretrained, weights=args.weights, train_percent=args.train_percent,
                 final_acc1=top1.avg, final_acc5=top5.avg, best_acc1=best["acc1"], best_acc5=best["acc5"])
    (args.checkpoint_dir / "final.json").write_text(json.dumps(final, indent=2))
    log(final, stats_file)


if __name__ == "__main__":
    main()
