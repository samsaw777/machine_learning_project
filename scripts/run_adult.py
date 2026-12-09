"""Adult income: three custom target encoders + shared HGB, and official CatBoost.

Usage: python scripts/run_adult.py --config configs/full.yaml --out results/full
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from te.data import CATEGORICAL, NUMERIC, TARGET, load_adult  # noqa: E402
from te.pipeline import CUSTOM_METHODS, compute_metrics, fit_predict_catboost, fit_predict_custom  # noqa: E402
from te.utils import env_info, load_config, now, write_json  # noqa: E402

RARE_MAX = 10


def native_country_groups(X_train, X_test):
    counts = X_train["native-country"].value_counts()
    k = counts.reindex(X_test["native-country"].to_numpy()).fillna(0).to_numpy()
    return np.where(k == 0, "unseen", np.where(k <= RARE_MAX, "rare", "frequent"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out) / "adult"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    train_full, test, data_info = load_adult(ROOT / "data" / "raw")
    write_json(data_info, out / "dataset_info.json")
    print("overlap:", data_info["overlap"])
    X_off, y_off = train_full.drop(columns=[TARGET]), train_full[TARGET].to_numpy()
    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET].to_numpy()  # used ONLY inside compute_metrics below

    rows, runs, sub_rows = [], [], []
    for seed in cfg["seeds"]:
        idx_tr, idx_val = train_test_split(np.arange(len(X_off)), test_size=cfg["val_size"],
                                           stratify=y_off, random_state=seed)
        X_tr, X_val = X_off.iloc[idx_tr].reset_index(drop=True), X_off.iloc[idx_val].reset_index(drop=True)
        y_tr, y_val = y_off[idx_tr], y_off[idx_val]
        labels = {"train_resub": y_tr, "train_infer": y_tr, "val": y_val, "test": y_test}
        nc_group = native_country_groups(X_tr, X_test)

        for method in CUSTOM_METHODS + ["catboost"]:
            t0 = time.time()
            if method == "catboost":
                r = fit_predict_catboost(X_tr, y_tr, X_val, y_val, {"val": X_val, "test": X_test},
                                         CATEGORICAL, NUMERIC, cfg["catboost"], seed)
            else:
                r = fit_predict_custom(method, X_tr, y_tr, {"val": X_val, "test": X_test},
                                       CATEGORICAL, NUMERIC, cfg["encoder"], cfg["hgb"], seed)
            for split, p in r["preds"].items():
                m = compute_metrics(labels[split], p)
                rows.append({"seed": seed, "method": method, "split": split, **m})
            for g in ("frequent", "rare", "unseen"):
                mask = nc_group == g
                m = compute_metrics(y_test[mask], r["preds"]["test"][mask])
                sub_rows.append({"seed": seed, "method": method, "feature": "native-country",
                                 "group": g, **m})
            runs.append({"seed": seed, "method": method, "n_train": len(X_tr), "n_val": len(X_val),
                         "n_test": len(X_test), "n_iter": r["n_iter"], "timing": r["timing"],
                         "model_params": r["model_params"], "features": r["features"]})
            te = [x for x in rows if x["seed"] == seed and x["method"] == method and x["split"] == "test"][0]
            print(f"seed={seed} {method:10s} test AUC={te['roc_auc']:.4f} logloss={te['log_loss']:.4f} "
                  f"iters={r['n_iter']} ({time.time() - t0:.1f}s)", flush=True)
        # write after every seed so partial progress survives interruption
        pd.DataFrame(rows).to_csv(out / "metrics_by_seed.csv", index=False)
        pd.DataFrame(sub_rows).to_csv(out / "subgroups_native_country.csv", index=False)
        write_json(runs, out / "runs.json")

    df = pd.DataFrame(rows)
    metrics = ["roc_auc", "average_precision", "log_loss", "accuracy@0.5", "f1@0.5"]
    agg = df.groupby(["method", "split"])[metrics].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out / "summary_mean_std.csv", index=False)
    write_json({"command": " ".join(sys.argv), "config_path": args.config, "config": cfg,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)), "finished": now(),
                "runtime_s": time.time() - started, "env": env_info(),
                "dataset_sha256": data_info["sha256"],
                "notes": ["metrics unweighted; fnlwgt is a predictor, not a weight",
                          "configurations fixed in the config file before any run; no tuning",
                          "test labels used only for final metric computation",
                          "CatBoost uses validation partition for early stopping; HGB uses fixed max_iter",
                          "train_resub = custom-encoder training encodings; train_infer = full-training mapping applied to training rows (CatBoost: model.predict on training rows)"]},
               out / "manifest.json")
    print(agg[["roc_auc_mean", "roc_auc_std", "log_loss_mean"]].round(4).to_string())


if __name__ == "__main__":
    main()
