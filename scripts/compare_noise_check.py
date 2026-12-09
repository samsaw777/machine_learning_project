"""Professor feedback 11/20: compare label-noise results with noisy vs clean VALIDATION labels.

Reads results/noise_check/ablation/ (from configs/noise_check.yaml) and the Nov 22 results in
results/final/ablation/ and writes results/noise_check/noise_check_summary.md.
Usage: python scripts/compare_noise_check.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NC = ROOT / "results/noise_check/ablation"
FINAL = ROOT / "results/final/ablation/metrics_by_seed_adult_synthetic.csv"
KEY = ["seed", "method", "split"]
METRICS = ["roc_auc", "log_loss", "average_precision"]
SHOW = ["oof_te+hgb_fixed", "ordered_te+hgb_fixed", "oof_te+hgb_valsel", "ordered_te+hgb_valsel",
        "catboost_Plain_default_early", "catboost_Ordered_default_early",
        "catboost_Plain_default_fixed", "catboost_Ordered_default_fixed"]


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    m = pd.read_csv(NC / "metrics_by_seed_synthetic.csv")
    m = m[m.method != "oracle_p_true"].copy()
    m["noise"] = m.point.str.extract(r"noise_([0-9.]+)_")[0].astype(float)
    m["val"] = np.where(m.point.str.endswith("cleanval"), "clean", "noisy")
    runs = pd.DataFrame(json.loads((NC / "runs_synthetic.json").read_text()))
    runs["noise"] = runs.point.str.extract(r"noise_([0-9.]+)_")[0].astype(float)
    runs["val"] = np.where(runs.point.str.endswith("cleanval"), "clean", "noisy")
    out = ["# Noise-placement check (professor feedback 11/20)\n",
           "Each label-noise level was run twice, identical except for validation labels: **noisy val** "
           "(train + validation flipped; what the Nov 22 results used) vs **clean val** (only training labels "
           "flipped; the proposal's design). Training flips are the same rows in both. Test labels are clean. "
           "3 seeds (42/43/44); means shown.\n"]

    # ---- check 1: methods that never read validation labels must be identical
    # the "val" split is scored against the validation labels, which are exactly what differs between
    # the two versions, so only train/test scores can show whether predictions changed
    fixed = m[(m.method.str.endswith("hgb_fixed") | m.method.str.endswith("_fixed")) & (m.split != "val")]
    piv = fixed.pivot_table(index=["noise", "seed", "method", "split"], columns="val", values=METRICS)
    d1 = max(float((piv[(k, "clean")] - piv[(k, "noisy")]).abs().max()) for k in METRICS)
    th = runs[runs.method.str.endswith("hgb_fixed")].groupby(["noise", "seed"]).y_train_sha.nunique()
    out.append("## Check 1: training labels identical, and validation-blind methods unaffected\n")
    out.append(f"- Training-label fingerprint: one hash per (noise level, seed) across noisy-val and clean-val runs: "
               f"**{'PASS' if (th == 1).all() else 'FAIL'}**.")
    vh = runs.groupby(["noise", "seed"]).y_val_sha.nunique()
    out.append(f"- Validation-label fingerprints differ between the two versions at every (noise, seed): "
               f"**{'PASS' if (vh == 2).all() else 'FAIL'}**.")
    out.append(f"- Methods that never read validation labels (HGB fixed-300 and CatBoost fixed-iteration; 7 methods), max |difference| in AUC / log loss / AP over all "
               f"noise levels, seeds and train/test splits: **{d1:.1e}** ({'identical, PASS' if d1 == 0 else 'NOT identical, FAIL'}).\n")

    # ---- check 2: noisy-val runs reproduce the Nov 22 numbers
    if FINAL.exists():
        old = pd.read_csv(FINAL)
        out.append("## Check 2: noisy-validation runs reproduce the Nov 22 results\n")
        for lvl in (0.2, 0.4):
            a = old[(old.dataset == "synthetic") & (old.point == f"noise_{lvl}")].set_index(KEY)[METRICS]
            b = m[(m.noise == lvl) & (m.val == "noisy")].set_index(KEY)[METRICS]
            j = a.add_suffix("_old").join(b.add_suffix("_new"), how="inner")
            d2 = max(float((j[f"{k}_old"] - j[f"{k}_new"]).abs().max()) for k in METRICS)
            out.append(f"- noise {lvl}: {len(j)} (seed, method, split) rows matched; max |difference| **{d2:.1e}** "
                       f"({'PASS' if d2 == 0 else 'FAIL'}).")
        out.append("")

    # ---- results side by side
    te = m[m.split == "test"]
    g = te.groupby(["noise", "val", "method"])[["roc_auc", "log_loss"]].mean()
    it = runs.groupby(["noise", "val", "method"]).n_iter.mean()
    out.append("## Test AUC / log loss: noisy vs clean validation\n")
    rows = []
    for lvl in sorted(te.noise.unique()):
        for meth in SHOW:
            r = {"noise": lvl, "method": meth}
            for v in ("noisy", "clean"):
                a, l = g.loc[(lvl, v, meth)]
                r[f"{v} val: AUC / log loss"] = f"{a:.4f} / {l:.4f}"
                r[f"{v} val: iters"] = f"{it.loc[(lvl, v, meth)]:.0f}"
            a_n, l_n = g.loc[(lvl, "noisy", meth)]
            a_c, l_c = g.loc[(lvl, "clean", meth)]
            r["Δ AUC (clean − noisy)"] = f"{a_c - a_n:+.4f}"
            rows.append(r)
    out.append(md(pd.DataFrame(rows)) + "\n")

    # ---- do the conclusions change?
    out.append("## Do the Nov 22 noise conclusions change?\n")
    rows = []
    for lvl in sorted(te.noise.unique()):
        for v in ("noisy", "clean"):
            s = te[(te.noise == lvl) & (te.val == v)].pivot_table(index="seed", columns="method", values=["roc_auc", "log_loss"])
            cb = s[("roc_auc", "catboost_Ordered_default_early")]
            rows.append({
                "noise": lvl, "validation": v,
                "CatBoost(Ordered, early) − OOF+HGB fixed, AUC": f"{(cb - s[('roc_auc', 'oof_te+hgb_fixed')]).mean():+.4f}",
                "CatBoost(Ordered, early) − OOF+HGB valsel, AUC": f"{(cb - s[('roc_auc', 'oof_te+hgb_valsel')]).mean():+.4f}",
                "Plain vs Ordered (early), Δ log loss %": f"{(100 * (s[('log_loss', 'catboost_Plain_default_early')] / s[('log_loss', 'catboost_Ordered_default_early')] - 1)).mean():+.2f}",
                "OOF vs ordered (valsel), Δ AUC": f"{(s[('roc_auc', 'oof_te+hgb_valsel')] - s[('roc_auc', 'ordered_te+hgb_valsel')]).mean():+.4f}",
            })
    out.append(md(pd.DataFrame(rows)) + "\n")
    (ROOT / "results/noise_check/noise_check_summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
