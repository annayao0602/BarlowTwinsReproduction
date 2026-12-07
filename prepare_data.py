"""Download CIFAR-10/100 
"""
import argparse
from pathlib import Path

import torchvision

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("--imagefolder", action="store_true", help="also export CIFAR-10 train as ImageFolder")
p.add_argument("--official-logs", action="store_true",
               help="also download the official ImageNet training/eval logs for comparison plots")
args = p.parse_args()
args.root.mkdir(parents=True, exist_ok=True)

c10 = torchvision.datasets.CIFAR10(args.root, train=True, download=True)
torchvision.datasets.CIFAR10(args.root, train=False, download=True)
torchvision.datasets.CIFAR100(args.root, train=True, download=True)
torchvision.datasets.CIFAR100(args.root, train=False, download=True)
print(f"CIFAR-10/100 ready in {args.root}")

if args.imagefolder:
    out = args.root / "cifar10_imagefolder" / "train"
    for i, (img, y) in enumerate(c10):
        d = out / c10.classes[y]
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / f"{i:05d}.png")
    print(f"ImageFolder export: {out.parent}")

if args.official_logs:
    import urllib.request
    base = "https://dl.fbaipublicfiles.com/barlowtwins/ljng/"
    dst = Path(__file__).resolve().parent / "official_logs"
    dst.mkdir(exist_ok=True)
    for name in ("stats.txt", "cls_stats.txt"):
        urllib.request.urlretrieve(base + name, dst / name)
        print(f"downloaded official {name} -> {dst / name}")
