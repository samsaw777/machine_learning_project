"""Items 1 + 2: isolate ordered boosting and remove the early-stopping asymmetry.

CatBoost grid (official implementation, raw categoricals):
    boosting_type {Plain, Ordered} x CTR {default, max_ctr_complexity=1} x stopping {early, fixed}
CatBoost computes ordered target statistics in every configuration, so Plain vs Ordered
isolates ordered *boosting* with ordered TS held fixed.

HGB with the custom encoders, under two stopping rules:
    hgb_fixed  - checkpoint setting (300 iterations, no validation use)
    hgb_valsel - iteration count chosen on the same external validation split CatBoost uses,
                 with CatBoost's iteration cap and learning rate for that dataset

Usage:
  python scripts/run_catboost_ablation.py --config configs/final.yaml --out results/final [--datasets adult synthetic]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from te.experiments import all_tasks, emit_oracle, emit_rows, summarize  # noqa: E402
from te.pipeline import fit_predict_catboost, fit_predict_custom, label_hash  # noqa: E402
from te.utils import env_info, load_config, now, peak_rss_mb, write_json  # noqa: E402

GROUP_BY = ["dataset", "point", "family", "method", "boosting", "ctr", "stopping", "split"]


def catboost_variants(base: dict, acfg: dict):
    for boost in acfg["catboost_boosting"]:
        for ctr_name, ctr_over in acfg["catboost_ctr"].items():
            for stop in acfg["catboost_stopping"]:
                p = {**base, "boosting_type": boost, **ctr_over}
                if stop == "fixed":
                    p.pop("od_type", None)
                    p.pop("od_wait", None)
                    p["use_best_model"] = False
                yield f"catboost_{boost}_{ctr_name}_{stop}", {"boosting": boost, "ctr": ctr_name, "stopping": stop}, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["adult", "synthetic"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    acfg = cfg["ablation"]
    out = Path(args.out) / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.datasets)
    started = time.time()

    rows, sub_rows, runs = [], [], []
    for task in all_tasks(ROOT, cfg, args.datasets):
        t_task = time.time()
        cb_base = cfg["synthetic"]["catboost"] if task.dataset == "synthetic" else cfg["catboost"]
        audit = {"y_train_sha": label_hash(task.y_tr), "y_val_sha": label_hash(task.y_val)}
        emit_oracle(task, rows, sub_rows)
        evals = {"val": task.X_val, "test": task.X_test}

        for name, extra, params in catboost_variants(cb_base, acfg):
            r = fit_predict_catboost(task.X_tr, task.y_tr, task.X_val, task.y_val, evals,
                                     task.cat_cols, task.num_cols, params, task.seed)
            emit_rows(task, name, r, {"family": "catboost", **extra}, rows, sub_rows)
            runs.append({**task.key, "method": name, **extra, **audit, "n_iter": r["n_iter"],
                         "tree_count": r["tree_count"], "timing": r["timing"], "params_requested": params,
                         "model_params": r["model_params"]})

        hgb_sel = {**cfg["hgb"], **acfg["hgb_val_select"][task.dataset]}
        for enc in acfg["hgb_methods"]:
            for stop, hcfg, vs in (("fixed", cfg["hgb"], None), ("valsel", hgb_sel, (task.X_val, task.y_val))):
                name = f"{enc}+hgb_{stop}"
                r = fit_predict_custom(enc, task.X_tr, task.y_tr, evals, task.cat_cols, task.num_cols,
                                       cfg["encoder"], hcfg, task.seed, val_select=vs)
                extra = {"family": "hgb", "encoder": enc, "stopping": stop}
                emit_rows(task, name, r, extra, rows, sub_rows)
                runs.append({**task.key, "method": name, **extra, **audit, "n_iter": r["n_iter"],
                             "max_iter": r["max_iter"], "timing": r["timing"], "hgb_params": hcfg})

        done = [x for x in rows if x["seed"] == task.seed and x["dataset"] == task.dataset
                and x["point"] == task.point and x["split"] == "test" and x["method"] != "oracle_p_true"]
        best = max(done, key=lambda x: x["roc_auc"])
        print(f"{task.dataset}:{task.point} seed={task.seed} done in {time.time() - t_task:.0f}s "
              f"(best test AUC {best['roc_auc']:.4f} {best['method']}; peak RSS {peak_rss_mb():.0f} MB)", flush=True)
        pd.DataFrame(rows).to_csv(out / f"metrics_by_seed_{tag}.csv", index=False)
        pd.DataFrame(sub_rows).to_csv(out / f"subgroups_{tag}.csv", index=False)
        write_json(runs, out / f"runs_{tag}.json")

    summarize(rows, GROUP_BY).to_csv(out / f"summary_mean_std_{tag}.csv", index=False)
    if sub_rows:
        summarize(sub_rows, GROUP_BY[:-1] + ["group"]).to_csv(out / f"subgroups_summary_{tag}.csv", index=False)

    # label-noise / fairness audit: every method within a task must have seen identical labels
    rj = pd.DataFrame(runs)
    n_hashes = rj.groupby(["dataset", "point", "seed"])[["y_train_sha", "y_val_sha"]].nunique()
    assert (n_hashes == 1).all().all(), "methods within a task saw different labels"

    write_json({"command": " ".join(sys.argv), "config_path": args.config, "config": cfg,
                "datasets": args.datasets, "finished": now(), "runtime_s": time.time() - started,
                "peak_rss_mb": peak_rss_mb(), "env": env_info(),
                "label_audit": "passed: one y_train/y_val hash per (dataset, point, seed) across all methods",
                "notes": ["CatBoost always uses ordered target statistics; boosting_type switches only the boosting scheme",
                          "stopping=early: od_type Iter, od_wait, use_best_model on the external validation split",
                          "stopping=fixed: all iterations, eval set only monitored",
                          "hgb_valsel: iteration minimising validation log loss, from a model fitted to the cap; encoder never sees validation labels",
                          "test labels used only for metrics",
                          "synthetic train/val labels noisy, test clean; CatBoost early stopping and hgb_valsel therefore select on noisy validation labels"]},
               out / f"manifest_{tag}.json")


if __name__ == "__main__":
    main()
