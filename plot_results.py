"""Makes figures for result comparison
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Categorical slots (fixed order) + text inks
C = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlesize": 11,
})

LABELS = {"barlow": "Barlow Twins", "lin_barlow": "Barlow Twins", "simclr": "SimCLR (baseline)",
          "abl_invariance_only": "BT invariance-only", "abl_redundancy_only": "BT redundancy-only",
          "random": "Random init", "sup_scratch": "Supervised (scratch)"}

# Published reference numbers (top-1 %, linear eval)
PAPER_IMAGENET = [  # Zbontar et al. 2021, Table 1 (ResNet-50, ImageNet)
    ("Supervised", 76.5), ("SimCLR", 69.3), ("MoCo v2", 71.1), ("SimSiam", 71.3),
    ("SwAV (no multi-crop)", 71.8), ("BYOL", 74.3), ("Barlow Twins", 73.2)]
PAPER_ABLATION = [  # Table 5, 300 epochs
    ("Baseline (full loss)", 71.4), ("Only invariance term", 57.3), ("Only redundancy term", 0.1)]
SOLO_CIFAR10 = [  # solo-learn (da Costa et al. 2022), ResNet-18, 1000 ep, CIFAR-10
    ("Barlow Twins", 92.10), ("SimCLR", 90.74), ("BYOL", 92.58), ("VICReg", 92.07), ("MoCo V2+", 92.94)]


def read_jsonl(path):
    out = []
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def plain_log(ax):
    """Log y-axis with plain numbers instead of 2.5x10^2 style ticks."""
    from matplotlib.ticker import FuncFormatter
    lo, hi = ax.get_ylim()
    if lo > 0 and hi / lo < 3:  # tiny range: a log axis would show no ticks, use linear
        ax.set_yscale("linear")
        return
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    def minor(v, _):  # label 2x and 5x minor ticks so short ranges still have numbers
        lead = round(v / 10 ** np.floor(np.log10(v)), 6) if v > 0 else 0
        return f"{v:g}" if lead in (2.0, 5.0) else ""
    ax.yaxis.set_minor_formatter(FuncFormatter(minor))


def label(name):
    if name.startswith("barlow_") and name.endswith("ep"):
        return f"Barlow Twins, full loss ({name[7:-2]} ep)"
    return LABELS.get(name, name)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8.5, color=INK)
    ax.plot([x], [y], "o", ms=5, color=color, mec="white", mew=1.5, zorder=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--official-logs", type=Path, default=Path("official_logs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pre = {}
    for d in sorted(args.runs.glob("*")) if args.runs.is_dir() else []:
        name = d.name
        e = read_jsonl(d / "epochs.jsonl")
        if e and "steps_per_epoch" in e[0]:  # pretraining runs only
            pre[name] = dict(epochs=e, steps=read_jsonl(args.runs / name / "stats.txt"))
    made = []

    # ---- Fig 1: Barlow Twins convergence (loss vs epoch, both terms, LR) ----
    if "barlow" in pre:
        e = pre["barlow"]["epochs"]; s = pre["barlow"]["steps"]
        ep = [r["epoch"] for r in e]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        ax = axes[0]
        if s:
            spe = e[0]["steps_per_epoch"]
            ax.plot([r["step"] / spe for r in s], [r["loss"] for r in s], color=C[0], alpha=0.25,
                    lw=1, label="per-step (logged)")
        ax.plot(ep, [r["loss"] for r in e], color=C[0], label="epoch mean")
        ax.set(title="(a) Barlow Twins loss vs epoch", xlabel="epoch", ylabel="loss", yscale="log")
        ax.legend()
        ax = axes[1]
        lam = None
        argsf = args.runs / "barlow" / "args.json"
        if argsf.is_file():
            lam = float(json.loads(argsf.read_text())["lambd"])
        ax.plot(ep, [r["on_diag"] for r in e], color=C[0], label="invariance: Σ(1−Cii)²")
        ax.plot(ep, [r["off_diag"] * (lam or 1) for r in e], color=C[1],
                label=f"redundancy: λ·Σ Cij²  (λ={lam})")
        ax.set(title="(b) The two terms of the objective", xlabel="epoch", ylabel="term value",
               yscale="log")
        ax.legend()
        ax = axes[2]
        if s:
            ax.plot([r["step"] / spe for r in s], [r["lr_weights"] for r in s], color=C[0])
        else:
            ax.plot(ep, [r["lr_weights"] for r in e], color=C[0])
        ax.set(title="(c) LARS learning rate (weights)", xlabel="epoch", ylabel="lr")
        for a in axes[:2]:
            plain_log(a)
        fig.tight_layout(); fig.savefig(args.out / "fig1_barlow_convergence.png"); plt.close(fig)
        made.append("fig1_barlow_convergence.png")

    # ---- Fig 2 / Fig 6: pretraining comparison (main methods, then loss ablations) ----
    def pretrain_fig(names, fname, title):
        runs = {n: pre[n] for n in names if n in pre}
        if not runs:
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for i, (name, d) in enumerate(runs.items()):
            pts = [(r["epoch"], r["knn_acc"]) for r in d["epochs"] if "knn_acc" in r]
            if pts:
                x, y = zip(*pts)
                axes[0].plot(x, y, color=C[i], label=label(name))
                end_label(axes[0], x[-1], y[-1], f"{y[-1]:.1f}%", C[i])
            axes[1].plot([r["epoch"] for r in d["epochs"]],
                         [r["loss"] / d["epochs"][0]["loss"] for r in d["epochs"]],
                         color=C[i], label=label(name))
        axes[0].set(title="(a) kNN top-1 on test set during pretraining", xlabel="epoch",
                    ylabel="kNN accuracy (%)")
        axes[1].set(title="(b) Loss relative to epoch-1 loss (losses differ in scale)",
                    xlabel="epoch", ylabel="loss / loss at epoch 1", yscale="log")
        for a in axes:
            a.legend()
        plain_log(axes[1])
        fig.suptitle(title, y=1.02, fontweight="bold")
        fig.tight_layout(); fig.savefig(args.out / fname); plt.close(fig)
        made.append(fname)

    pretrain_fig(["barlow", "simclr"], "fig2_pretraining_comparison.png",
                 "Barlow Twins vs. SimCLR: same backbone, augmentations, optimizer, epochs")
    short = sorted(n for n in pre if n.startswith("barlow_") and n.endswith("ep"))
    pretrain_fig(short + ["abl_invariance_only", "abl_redundancy_only"], "fig6_ablation_pretraining.png",
                 "Loss ablation (paper Table 5): full loss vs. one term only")

    # ---- Fig 3: cross-correlation matrix C, first vs last snapshot ----
    snaps = sorted((args.runs / "barlow").glob("corr_ep*.npy"))
    if snaps:
        pick = snaps if len(snaps) <= 4 else [snaps[0], snaps[len(snaps) // 3],
                                               snaps[2 * len(snaps) // 3], snaps[-1]]
        fig, axes = plt.subplots(1, len(pick), figsize=(3.6 * len(pick), 3.6))
        axes = np.atleast_1d(axes)
        for ax, f in zip(axes, pick):
            m = np.load(f)
            im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_title(f"epoch {int(f.stem[7:])}"); ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="C_ij")
        fig.suptitle("Cross-correlation matrix C (first 64 dims) → identity", y=1.02, fontweight="bold")
        fig.savefig(args.out / "fig3_crosscorr_matrix.png"); plt.close(fig)
        made.append("fig3_crosscorr_matrix.png")

    # ---- Fig 4 / Fig 7: linear-eval curves (main comparison, then ablations) ----
    def lin_fig(dirnames, fname, title):
        lin = {}
        for dn in dirnames:
            e = read_jsonl(args.runs / dn / "epochs.jsonl")
            if e:
                lin[dn.replace("lin_", "")] = e
        if not lin:
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for i, (name, e) in enumerate(lin.items()):
            ep = [r["epoch"] for r in e]
            axes[0].plot(ep, [r["train_loss"] for r in e], color=C[i], label=label(name))
            axes[1].plot(ep, [r["acc1"] for r in e], color=C[i], label=label(name))
            end_label(axes[1], ep[-1], e[-1]["acc1"], f"{e[-1]['acc1']:.1f}%", C[i])
        axes[0].set(title="(a) Training loss (cross-entropy)", xlabel="epoch", ylabel="loss")
        axes[1].set(title="(b) Test top-1 accuracy", xlabel="epoch", ylabel="accuracy (%)")
        for a in axes:
            a.legend()
        fig.suptitle(title, y=1.02, fontweight="bold")
        fig.tight_layout(); fig.savefig(args.out / fname); plt.close(fig)
        made.append(fname)

    lin_fig(["lin_barlow", "lin_simclr", "lin_random", "sup_scratch"], "fig4_linear_eval.png",
            "Linear evaluation on CIFAR-10 (frozen backbone) vs. baselines")
    lin_fig(["lin_" + n for n in short] + ["lin_abl_invariance_only", "lin_abl_redundancy_only"],
            "fig7_ablation_linear_eval.png", "Loss ablation: linear evaluation")

    # ---- Fig 5: official ImageNet run vs ours (small multiples, shared x = % of training) ----
    off = read_jsonl(args.official_logs / "stats.txt")
    if off and "barlow" in pre:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
        n_off = max(r["epoch"] for r in off) + 1
        axes[0].plot([100 * r["epoch"] / n_off for r in off], [r["loss"] for r in off],
                     color=C[3], lw=1)
        axes[0].set(title=f"Official: ImageNet, ResNet-50, {n_off} ep, bs 2048",
                    xlabel="% of training", ylabel="loss", yscale="log")
        e = pre["barlow"]["epochs"]
        axes[1].plot([100 * r["epoch"] / e[-1]["epoch"] for r in e], [r["loss"] for r in e], color=C[0])
        axes[1].set(title=f"Ours: CIFAR-10, ResNet-18, {e[-1]['epoch']} ep", xlabel="% of training",
                    ylabel="loss", yscale="log")
        for a in axes:
            plain_log(a)
        fig.suptitle("Training-loss shape: official ImageNet run vs. our CIFAR-10 run",
                     y=1.02, fontweight="bold")
        fig.tight_layout(); fig.savefig(args.out / "fig5_official_vs_ours.png"); plt.close(fig)
        made.append("fig5_official_vs_ours.png")

    # ---- Results table (markdown) ----
    rows = []
    for d in sorted(args.runs.iterdir()) if args.runs.is_dir() else []:
        f = d / "final.json"
        if f.is_file():
            r = json.loads(f.read_text())
            src = d.name
            rows.append(f"| {src} | {r['weights']} | {r['train_percent']}% | "
                        f"{r['final_acc1']:.2f} | {r['final_acc5']:.2f} | {r['best_acc1']:.2f} |")
    knn_rows = []
    for name, d in pre.items():
        e = d["epochs"]
        k = [r["knn_acc"] for r in e if "knn_acc" in r]
        knn_rows.append(f"| {label(name)} | {e[-1]['epoch']} | {e[-1]['loss']:.4f} | "
                        f"{k[-1] if k else float('nan'):.2f} | "
                        f"{sum(r['epoch_time'] for r in e) / 3600:.2f} |")
    md = ["# Results\n", "## Our pretraining runs (CIFAR-10, ResNet-18)\n",
          "| Method | Epochs | Final loss | kNN top-1 (%) | GPU hours |", "|---|---|---|---|---|",
          *knn_rows, "", "## Our evaluation runs\n",
          "| Run | Backbone | Labels | Final top-1 | Final top-5 | Best top-1 |", "|---|---|---|---|---|---|",
          *rows, "", "## Reference: paper (ImageNet, ResNet-50, linear eval top-1)\n",
          "| Method | Top-1 (%) |", "|---|---|", *[f"| {m} | {v} |" for m, v in PAPER_IMAGENET], "",
          "## Reference: paper loss ablation (300 ep, ImageNet)\n", "| Variant | Top-1 (%) |", "|---|---|",
          *[f"| {m} | {v} |" for m, v in PAPER_ABLATION], "",
          "## Reference: solo-learn CIFAR-10 (ResNet-18, 1000 ep, linear eval)\n",
          "| Method | Top-1 (%) |", "|---|---|", *[f"| {m} | {v} |" for m, v in SOLO_CIFAR10]]
    (args.out / "results.md").write_text("\n".join(md) + "\n")
    made.append("results.md")
    print("wrote:", ", ".join(made), "->", args.out)


if __name__ == "__main__":
    main()
