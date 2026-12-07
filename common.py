"""Shared helpers for the Barlow Twins reproduction.

"""
import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parent
OFFICIAL_DIR = ROOT / "barlowtwins"
OFFICIAL_COMMIT = "8e8d284ca0bc02f88b92328e53f9b901e86b4a3c"


def load_official(name):
    """Import official main.py / evaluate.py as a module (no argparse side effects)."""
    path = OFFICIAL_DIR / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found - run setup_env.sh (it clones the official repo).")
    spec = importlib.util.spec_from_file_location(f"official_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


official = load_official("main")          # off_diagonal, LARS, adjust_learning_rate, GaussianBlur, Solarization
official_eval = load_official("evaluate")  # accuracy, AverageMeter


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Backbone: ResNet-18 adapted to 32x32 inputs (standard CIFAR stem).
# MODIFICATION vs. official: official uses torchvision resnet50 for 224px
# ImageNet. On 32px images the 7x7/stride-2 conv + maxpool throw away too
# much resolution, so we use a 3x3/stride-1 stem and drop the maxpool.
# --------------------------------------------------------------------------
def cifar_resnet(arch="resnet18"):
    net = getattr(torchvision.models, arch)(zero_init_residual=True)  # same flag as official
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    feat_dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, feat_dim


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "fake": ((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "fake": 10}


class TwoViewTransform:
    """Mirror of official `Transform` (main.py) at 32px.

    Same asymmetric recipe as the paper: view 1 always blurred / never
    solarized, view 2 rarely blurred / solarized with p=0.2. Reuses the
    official GaussianBlur and Solarization classes.
    MODIFICATION: crop size 224 -> 32 and blur prob configurable (blur on
    32px images destroys most signal; solo-learn also disables it on CIFAR).
    """

    def __init__(self, dataset, blur_p=(0.0, 0.0), size=32):
        mean, std = STATS[dataset]

        def branch(blur, sol):
            return T.Compose([
                T.RandomResizedCrop(size, scale=(0.08, 1.0), interpolation=Image.BICUBIC),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                T.RandomGrayscale(p=0.2),
                official.GaussianBlur(p=blur),
                official.Solarization(p=sol),
                T.ToTensor(),
                T.Normalize(mean, std),
            ])

        self.transform = branch(blur_p[0], 0.0)
        self.transform_prime = branch(blur_p[1], 0.2)

    def __call__(self, x):
        return self.transform(x), self.transform_prime(x)


def eval_transform(dataset):
    mean, std = STATS[dataset]
    return T.Compose([T.ToTensor(), T.Normalize(mean, std)])


def linear_train_transform(dataset, size=32):
    # Official evaluate.py: RandomResizedCrop(224) + flip. Same recipe at 32px.
    mean, std = STATS[dataset]
    return T.Compose([T.RandomResizedCrop(size), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(mean, std)])


def get_dataset(name, root, train, transform):
    if name == "cifar10":
        return torchvision.datasets.CIFAR10(root, train=train, transform=transform, download=False)
    if name == "cifar100":
        return torchvision.datasets.CIFAR100(root, train=train, transform=transform, download=False)
    if name == "fake":  # smoke tests only - random images, no download needed
        return torchvision.datasets.FakeData(size=1024 if train else 256, image_size=(3, 32, 32),
                                             num_classes=10, transform=transform,
                                             random_offset=0 if train else 10_000)
    raise ValueError(name)


def dataset_targets(ds):
    if hasattr(ds, "targets"):
        return list(ds.targets)
    # FakeData: labels are generated deterministically per index
    return [int(ds[i][1]) for i in range(len(ds))]


def env_report():
    lines = [f"torch {torch.__version__} | torchvision {torchvision.__version__}",
             f"official repo: {OFFICIAL_DIR} @ {OFFICIAL_COMMIT[:10]}"]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            lines.append(f"GPU{i}: {p.name} ({p.total_memory / 2**30:.0f} GiB)")
    else:
        lines.append("CUDA not available - running on CPU")
    return "\n".join(lines)
