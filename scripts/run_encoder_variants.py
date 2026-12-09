"""Item 3: the paper's target-statistic variants (greedy/naive, holdout, leave-one-out, ordered)
plus 5-fold OOF, multi-permutation ordered encoding, and prior p = 0.5 vs the training base rate.

Controlled comparison: every variant feeds the same HGB (checkpoint settings, fixed 300
iterations), same splits and seeds; only the encoder (and prior) changes.

Usage:
  python scripts/run_encoder_variants.py --config configs/final.yaml --out results/final [--datasets adult synthetic]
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

from te.experiments import all_tasks, emit_oracle, emit_rows, summarize  # noqa: E402
from te.pipeline import fit_predict_custom, label_hash  # noqa: E402
from te.utils import env_info, load_config, now, peak_rss_mb, write_json  # noqa: E402

GROUP_BY = ["dataset", "point", "method", "encoder", "prior", "split"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["adult", "synthetic"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    vcfg = cfg["encoder_variants"]
    out = Path(args.out) / "encoder_variants"
    out.mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.datasets)
    started = time.time()

    rows, sub_rows, runs = [], [], []
    for task in all_tasks(ROOT, cfg, args.datasets):
        t_task = time.time()
        emit_oracle(task, rows, sub_rows)
        audit = {"y_train_sha": label_hash(task.y_tr)}
        for prior in vcfg["priors"]:
            for v in vcfg["variants"]:
                enc_cfg = {**cfg["encoder"], "prior": prior, "holdout_frac": vcfg["holdout_frac"],
                           **{k: v[k] for k in v if k not in ("name", "encoder")}}
                r = fit_predict_custom(v["encoder"], task.X_tr, task.y_tr, {"val": task.X_val, "test": task.X_test},
                                       task.cat_cols, task.num_cols, enc_cfg, cfg["hgb"], task.seed)
                prior_label = str(prior)
                extra = {"encoder": v["encoder"], "prior": prior_label}
                emit_rows(task, v["name"], r, extra, rows, sub_rows)
                enc = r["encoder"]
                # how many distinct training-encoding values per column (memorisation diagnostic)
                tr_enc = r["train_encoding"]
                distinct = {c: int(tr_enc[c].nunique()) for c in task.cat_cols}
                runs.append({**task.key, "method": v["name"], **extra, **audit, "resolved_prior": enc.prior,
                             "n_model_fit_rows": int(len(task.X_tr) if r["train_fit_mask"] is None
                                                     else np.sum(r["train_fit_mask"])),
                             "distinct_train_encodings": distinct, "n_iter": r["n_iter"],
                             "timing": r["timing"], "encoder_cfg": enc_cfg})
        te = [x for x in rows if x["seed"] == task.seed and x["dataset"] == task.dataset
              and x["point"] == task.point and x["split"] == "test" and x["method"] != "oracle_p_true"]
        msg = " ".join(f"{x['method']}/{x['prior']}={x['roc_auc']:.3f}" for x in te if x["prior"] == "0.5")
        print(f"{task.dataset}:{task.point} seed={task.seed} ({time.time() - t_task:.0f}s) {msg}", flush=True)
        pd.DataFrame(rows).to_csv(out / f"metrics_by_seed_{tag}.csv", index=False)
        pd.DataFrame(sub_rows).to_csv(out / f"subgroups_{tag}.csv", index=False)
        write_json(runs, out / f"runs_{tag}.json")

    summarize(rows, GROUP_BY).to_csv(out / f"summary_mean_std_{tag}.csv", index=False)
    if sub_rows:
        summarize(sub_rows, GROUP_BY[:-1] + ["group"]).to_csv(out / f"subgroups_summary_{tag}.csv", index=False)
    rj = pd.DataFrame(runs)
    assert (rj.groupby(["dataset", "point", "seed"])["y_train_sha"].nunique() == 1).all()

    write_json({"command": " ".join(sys.argv), "config_path": args.config, "config": cfg,
                "datasets": args.datasets, "finished": now(), "runtime_s": time.time() - started,
                "peak_rss_mb": peak_rss_mb(), "env": env_info(),
                "label_audit": "passed: one y_train hash per (dataset, point, seed) across all variants",
                "notes": ["all variants use the checkpoint HGB (fixed 300 iterations, no validation use)",
                          "holdout_te: model fitted on the non-statistics half only (n_model_fit_rows in runs)",
                          "loo_te leaks the own label by construction (paper Sec. 3.2)",
                          "ordered_te_x4 averages encodings over 4 permutations (not CatBoost's per-tree permutation scheme)",
                          "prior base_rate = training-label mean, resolved per fit (resolved_prior in runs)"]},
               out / f"manifest_{tag}.json")


if __name__ == "__main__":
    main()
