"""Synthetic sweeps (rarity, noise, unseen), a null check, and optional smoothing sensitivity.

Usage: python scripts/run_synthetic.py --config configs/full.yaml --out results/full
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from te.pipeline import CUSTOM_METHODS, compute_metrics, fit_predict_catboost, fit_predict_custom  # noqa: E402
from te.synthetic import CAT_COLS, NUM_COLS, count_groups, generate  # noqa: E402
from te.utils import env_info, load_config, now, write_json  # noqa: E402


def run_point(scenario, param, value, gen_params, scfg, cfg, seed, rows, sub_rows, runs):
    d = generate(scfg["n_train"], scfg["n_val"], scfg["n_test"], seed=seed, **gen_params)
    tr, va, te = d["train"], d["val"], d["test"]
    X = {k: v[CAT_COLS + NUM_COLS] for k, v in d.items()}
    labels = {"train_resub": tr.y.to_numpy(), "train_infer": tr.y.to_numpy(),
              "val": va.y.to_numpy(), "test": te.y.to_numpy()}
    groups = count_groups(tr["c"], te["c"], scfg["rare_max_count"])
    key = {"scenario": scenario, "param": param, "value": value, "seed": seed}
    # reference: AUC of the true probabilities on the clean test labels
    oracle = compute_metrics(te.y, te.p_true)
    rows.append({**key, "method": "oracle_p_true", "split": "test", **oracle})
    for method in CUSTOM_METHODS + ["catboost"]:
        if method == "catboost":
            r = fit_predict_catboost(X["train"], tr.y.to_numpy(), X["val"], va.y.to_numpy(),
                                     {"val": X["val"], "test": X["test"]}, CAT_COLS, NUM_COLS,
                                     scfg["catboost"], seed)
        else:
            r = fit_predict_custom(method, X["train"], tr.y.to_numpy(), {"val": X["val"], "test": X["test"]},
                                   CAT_COLS, NUM_COLS, cfg["encoder"], cfg["hgb"], seed)
        for split, p in r["preds"].items():
            rows.append({**key, "method": method, "split": split, **compute_metrics(labels[split], p)})
        for g in ("frequent", "rare", "unseen"):
            mask = groups == g
            sub_rows.append({**key, "method": method, "group": g,
                             **compute_metrics(labels["test"][mask], r["preds"]["test"][mask])})
        runs.append({**key, "method": method, "n_iter": r["n_iter"], "timing": r["timing"]})
    for g in ("frequent", "rare", "unseen"):
        mask = groups == g
        sub_rows.append({**key, "method": "oracle_p_true", "group": g,
                         **compute_metrics(labels["test"][mask], te.p_true.to_numpy()[mask])})


def smoothing_sensitivity(scfg, cfg, seeds):
    """Vary a on the synthetic baseline; score on the synthetic VALIDATION split only."""
    out = []
    for seed in seeds:
        d = generate(scfg["n_train"], scfg["n_val"], scfg["n_test"], seed=seed, **scfg["baseline"])
        Xtr, Xva = d["train"][CAT_COLS + NUM_COLS], d["val"][CAT_COLS + NUM_COLS]
        for a in scfg["smoothing_sensitivity"]["values"]:
            enc_cfg = {**cfg["encoder"], "smoothing": a}
            for method in CUSTOM_METHODS:
                r = fit_predict_custom(method, Xtr, d["train"].y.to_numpy(), {"val": Xva},
                                       CAT_COLS, NUM_COLS, enc_cfg, cfg["hgb"], seed)
                out.append({"seed": seed, "smoothing": a, "method": method, "split": "val",
                            **compute_metrics(d["val"].y, r["preds"]["val"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    scfg = cfg["synthetic"]
    out = Path(args.out) / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    points = [("null_check", "null_check", 0, scfg["null_check"])]
    for scen, sw in scfg["sweeps"].items():
        for v in sw["values"]:
            points.append((scen, sw["param"], v, {**scfg["baseline"], sw["param"]: v}))

    rows, sub_rows, runs = [], [], []
    for seed in scfg["seeds"]:
        for scen, param, v, gp in points:
            t0 = time.time()
            run_point(scen, param, v, gp, scfg, cfg, seed, rows, sub_rows, runs)
            print(f"seed={seed} {scen}:{param}={v} done ({time.time() - t0:.1f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out / "metrics_by_seed.csv", index=False)
            pd.DataFrame(sub_rows).to_csv(out / "subgroups.csv", index=False)
    write_json(runs, out / "runs.json")

    df = pd.DataFrame(rows)
    metrics = ["roc_auc", "average_precision", "log_loss", "accuracy@0.5", "f1@0.5"]
    agg = df.groupby(["scenario", "param", "value", "method", "split"])[metrics].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out / "summary_mean_std.csv", index=False)

    sens_done = False
    if scfg.get("smoothing_sensitivity", {}).get("enabled"):
        pd.DataFrame(smoothing_sensitivity(scfg, cfg, scfg["seeds"])).to_csv(out / "smoothing_sensitivity_val.csv", index=False)
        sens_done = True

    write_json({"command": " ".join(sys.argv), "config_path": args.config, "config": cfg,
                "finished": now(), "runtime_s": time.time() - started, "env": env_info(),
                "smoothing_sensitivity_executed": sens_done,
                "notes": ["train/val labels flipped with label_noise; test labels clean",
                          "subgroups defined by training-set counts of feature 'c' only",
                          "'oracle_p_true' rows score the true generating probabilities (reference ceiling)",
                          "CatBoost uses validation split for early stopping; HGB fixed max_iter"]},
               out / "manifest.json")


if __name__ == "__main__":
    main()
