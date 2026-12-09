"""Plots from saved result CSVs (no model fitting here).

Usage: python scripts/make_plots.py --results results/full
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METHODS = ["naive_te", "oof_te", "ordered_te", "catboost"]
LABEL = {"naive_te": "Naive TE + HGB", "oof_te": "OOF TE + HGB", "ordered_te": "Ordered-prefix TE + HGB",
         "catboost": "CatBoost (system benchmark)", "oracle_p_true": "Oracle (true p)"}
COLOR = {"naive_te": "#2a78d6", "oof_te": "#eb6834", "ordered_te": "#1baf7a", "catboost": "#eda100",
         "oracle_p_true": "#8a8985"}
MARKER = {"naive_te": "o", "oof_te": "s", "ordered_te": "^", "catboost": "D", "oracle_p_true": ""}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 11, "figure.facecolor": "white", "axes.facecolor": "white",
                     "legend.frameon": False})


def adult_heldout(res: Path, figs: Path):
    df = pd.read_csv(res / "adult" / "metrics_by_seed.csv")
    panels = [("roc_auc", "ROC-AUC (higher is better)"),
              ("average_precision", "Average precision (higher is better)"),
              ("log_loss", "Log loss (lower is better)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (m, title) in zip(axes, panels):
        for j, split in enumerate(["val", "test"]):
            for i, meth in enumerate(METHODS):
                v = df[(df.method == meth) & (df.split == split)][m].to_numpy()
                x = i + (j - 0.5) * 0.36
                ax.scatter(np.full_like(v, x), v, s=22, color=COLOR[meth], alpha=0.55,
                           marker="o" if split == "val" else "D", edgecolor="white", linewidth=0.8, zorder=3)
                ax.hlines(v.mean(), x - 0.13, x + 0.13, color=INK, linewidth=2, zorder=4)
        ax.set_xticks(range(len(METHODS)), [LABEL[k].replace(" + HGB", "\n+ HGB").replace(" (", "\n(") for k in METHODS],
                      fontsize=8)
        ax.set_title(title)
    axes[0].scatter([], [], marker="o", color=MUTED, label="validation (left of pair)")
    axes[0].scatter([], [], marker="D", color=MUTED, label="official test (right of pair)")
    axes[0].plot([], [], color=INK, linewidth=2, label="mean over seeds")
    fig.legend(loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    n_seeds = df.seed.nunique()
    fig.suptitle(f"Adult: held-out performance by method (points = {n_seeds} seeds; validation partition differs by seed, test file fixed)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(figs / "adult_heldout_by_method.png", dpi=150)
    plt.close(fig)


def adult_train_vs_heldout(res: Path, figs: Path):
    df = pd.read_csv(res / "adult" / "metrics_by_seed.csv")
    splits = [("train_resub", "train rows,\nresubstitution\n(actual training\nencodings)"),
              ("train_infer", "train rows,\ninference mapping\n(CatBoost: predict\non train)"),
              ("val", "validation"), ("test", "official test")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (m, title) in zip(axes, [("roc_auc", "ROC-AUC (higher is better)"), ("log_loss", "Log loss (lower is better)")]):
        w = 0.2
        for i, meth in enumerate(METHODS):
            for j, (s, _) in enumerate(splits):
                v = df[(df.method == meth) & (df.split == s)][m]
                x = j + (i - 1.5) * w
                if v.empty:
                    continue
                ax.bar(x, v.mean(), width=w * 0.9, color=COLOR[meth], yerr=v.std() if len(v) > 1 else None,
                       capsize=2, label=LABEL[meth] if j == 1 else None, edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(splits)), [t for _, t in splits], fontsize=8)
        lo = df[df.method.isin(METHODS)][m]
        ax.set_ylim(lo.min() - 0.02 * (1 if m == "roc_auc" else 3), lo.max() + 0.01)
        ax.text(1.5 * w, ax.get_ylim()[0], " CatBoost: n/a", rotation=90, va="bottom", ha="center",
                fontsize=7, color=MUTED)
        ax.set_title(title)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Adult: train vs held-out (mean ± sd over seeds; y-axis truncated). CatBoost has no 'resubstitution' encoding we can extract (n/a).",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "adult_train_vs_heldout.png", dpi=150)
    plt.close(fig)


def synthetic_sweeps(res: Path, figs: Path):
    df = pd.read_csv(res / "synthetic" / "metrics_by_seed.csv")
    df = df[df.split == "test"]
    sweeps = [("rarity", "n_levels", "Number of levels of c (more = rarer levels)", True),
              ("noise", "label_noise", "Train/val label-flip probability", False),
              ("unseen", "unseen_frac", "Fraction of eval rows with unseen levels", False)]
    for metric, ylab, fname in [("roc_auc", "Test ROC-AUC (higher is better)", "synthetic_sweeps_auc.png"),
                                ("log_loss", "Test log loss (lower is better)", "synthetic_sweeps_logloss.png")]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        for ax, (scen, param, xlabel, logx) in zip(axes, sweeps):
            d = df[df.scenario == scen]
            for meth in METHODS + (["oracle_p_true"] if metric == "roc_auc" else []):
                g = d[d.method == meth].groupby("value")[metric].agg(["mean", "std"]).reset_index()
                ax.errorbar(g["value"], g["mean"], yerr=g["std"], color=COLOR[meth], marker=MARKER[meth] or None,
                            markersize=6, linewidth=2, capsize=2, label=LABEL[meth],
                            linestyle="--" if meth == "oracle_p_true" else "-")
            if logx:
                ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_title(f"{scen} sweep")
        axes[0].set_ylabel(ylab)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
        fig.suptitle(f"Synthetic sweeps, one factor varied at a time (mean ± sd over {df.seed.nunique()} seeds; test labels are clean)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(figs / fname, dpi=150)
        plt.close(fig)


def synthetic_subgroups(res: Path, figs: Path, scen="unseen", value=0.3):
    df = pd.read_csv(res / "synthetic" / "subgroups.csv")
    d = df[(df.scenario == scen) & (np.isclose(df.value, value))]
    if d.empty:
        return
    groups = ["frequent", "rare", "unseen"]
    meths = METHODS + ["oracle_p_true"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, (m, title) in zip(axes, [("roc_auc", "ROC-AUC (higher is better)"), ("log_loss", "Log loss (lower is better)")]):
        w = 0.16
        for i, meth in enumerate(meths):
            for j, g in enumerate(groups):
                v = d[(d.method == meth) & (d.group == g)][m].dropna()
                if v.empty:
                    continue
                ax.bar(j + (i - 2) * w, v.mean(), width=w * 0.9, color=COLOR[meth],
                       yerr=v.std() if len(v) > 1 else None, capsize=2, edgecolor="white",
                       hatch="//" if meth == "oracle_p_true" else None, label=LABEL[meth] if j == 0 else None)
        ns = [d[(d.method == "naive_te") & (d.group == g)] for g in groups]
        ax.set_xticks(range(3), [f"{g}\nmean n={x.n.mean():.0f}, pos={x.n_pos.mean():.0f}" for g, x in zip(groups, ns)],
                      fontsize=8)
        ax.set_title(title)
        if m == "roc_auc":
            ax.set_ylim(0.4, 1.0)
            ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Synthetic test subgroups by TRAINING count of c (unseen=0, rare=1-10, frequent>10); scenario {scen}={value}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "synthetic_subgroups.png", dpi=150)
    plt.close(fig)


def null_check(res: Path, figs: Path):
    df = pd.read_csv(res / "synthetic" / "metrics_by_seed.csv")
    d = df[(df.scenario == "null_check") & df.method.isin(METHODS)]
    splits = [("train_resub", "train:\nresubstitution"), ("train_infer", "train:\ninference map"),
              ("val", "validation"), ("test", "test")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.2
    for i, meth in enumerate(METHODS):
        for j, (s, _) in enumerate(splits):
            v = d[(d.method == meth) & (d.split == s)].roc_auc
            if v.empty:
                continue
            ax.bar(j + (i - 1.5) * w, v.mean(), width=w * 0.9, color=COLOR[meth], yerr=v.std() if len(v) > 1 else None,
                   capsize=2, edgecolor="white", label=LABEL[meth] if j == 1 else None)
    ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1)
    ax.text(-0.45, 0.505, "chance", color=MUTED, fontsize=8, ha="left")
    ax.set_xticks(range(4), [t for _, t in splits], fontsize=8)
    ax.set_ylabel("ROC-AUC (labels are pure noise; 0.5 = no signal)")
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Null check: random labels, 8000 near-singleton levels")
    fig.tight_layout()
    fig.savefig(figs / "synthetic_null_check.png", dpi=150)
    plt.close(fig)


def smoothing(res: Path, figs: Path):
    p = res / "synthetic" / "smoothing_sensitivity_val.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (m, title) in zip(axes, [("roc_auc", "Validation ROC-AUC (higher is better)"),
                                     ("log_loss", "Validation log loss (lower is better)")]):
        for meth in METHODS[:3]:
            g = df[df.method == meth].groupby("smoothing")[m].agg(["mean", "std"]).reset_index()
            x = g["smoothing"].replace(0, 0.3)  # place a=0 on the log axis
            ax.errorbar(x, g["mean"], yerr=g["std"], color=COLOR[meth], marker=MARKER[meth], linewidth=2,
                        capsize=2, label=LABEL[meth])
        ax.set_xscale("log")
        ticks = sorted(df.smoothing.unique())
        ax.set_xticks([t if t > 0 else 0.3 for t in ticks], [str(t) for t in ticks])
        ax.set_xlabel("smoothing strength a (prior p = 0.5)")
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.suptitle("Smoothing sensitivity on synthetic baseline VALIDATION split (not used to choose Adult settings)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(figs / "synthetic_smoothing_sensitivity.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    res = Path(ap.parse_args().results)
    figs = res / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    if (res / "adult" / "metrics_by_seed.csv").exists():
        adult_heldout(res, figs)
        adult_train_vs_heldout(res, figs)
    if (res / "synthetic" / "metrics_by_seed.csv").exists():
        synthetic_sweeps(res, figs)
        synthetic_subgroups(res, figs)
        null_check(res, figs)
        smoothing(res, figs)
    print("figures:", sorted(p.name for p in figs.glob("*.png")))


if __name__ == "__main__":
    main()
