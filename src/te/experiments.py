"""Shared task construction for the final-project experiments.

Each task is one (dataset, scenario point, seed) with train / validation / test frames built
exactly as in scripts/run_adult.py and scripts/run_synthetic.py, so new results are
comparable with the checkpoint results. Test labels are carried only for metric computation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import (AMAZON_CATEGORICAL, AMAZON_TARGET, CATEGORICAL, NUMERIC, TARGET, load_adult,
                   load_amazon)
from .synthetic import CAT_COLS, NUM_COLS, count_groups, generate


@dataclass
class Task:
    dataset: str          # "adult" | "synthetic"
    point: str            # scenario name ("official" for Adult)
    seed: int
    X_tr: pd.DataFrame
    y_tr: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    cat_cols: list
    num_cols: list
    test_groups: np.ndarray | None = None      # frequent / rare / unseen by training count
    p_true_test: np.ndarray | None = None      # synthetic only
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> dict:
        return {"dataset": self.dataset, "point": self.point, "seed": self.seed}

    @property
    def labels(self) -> dict:
        return {"train_resub": self.y_tr, "train_infer": self.y_tr, "val": self.y_val, "test": self.y_test}


def adult_tasks(root: Path, cfg: dict):
    train_full, test, info = load_adult(root / "data" / "raw")
    X_off, y_off = train_full.drop(columns=[TARGET]), train_full[TARGET].to_numpy()
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET].to_numpy()
    for seed in cfg["seeds"]:
        idx_tr, idx_val = train_test_split(np.arange(len(X_off)), test_size=cfg["val_size"],
                                           stratify=y_off, random_state=seed)
        X_tr = X_off.iloc[idx_tr].reset_index(drop=True)
        X_val = X_off.iloc[idx_val].reset_index(drop=True)
        yield Task("adult", "official", seed, X_tr, y_off[idx_tr], X_val, y_off[idx_val],
                   X_test, y_test, list(CATEGORICAL), list(NUMERIC), meta={"sha256": info["sha256"]})


def amazon_tasks(root: Path, cfg: dict):
    """Amazon has no official labelled test set. A stratified test split (amazon.test_size,
    amazon.test_seed) is drawn ONCE and fixed across seeds, mirroring Adult's fixed official test
    file; each seed then draws its own stratified validation split from the rest (val_size).
    Test subgroups use the training count of RESOURCE (the highest-cardinality column)."""
    acfg = cfg["amazon"]
    df, info = load_amazon(root / "data" / "raw")
    X, y = df[AMAZON_CATEGORICAL], df[AMAZON_TARGET].to_numpy()
    idx_rest, idx_test = train_test_split(np.arange(len(df)), test_size=acfg["test_size"], stratify=y,
                                          random_state=acfg["test_seed"])
    X_test, y_test = X.iloc[idx_test].reset_index(drop=True), y[idx_test]
    for seed in cfg["seeds"]:
        i_tr, i_val = train_test_split(idx_rest, test_size=cfg["val_size"], stratify=y[idx_rest], random_state=seed)
        X_tr = X.iloc[i_tr].reset_index(drop=True)
        yield Task("amazon", "amazon", seed, X_tr, y[i_tr], X.iloc[i_val].reset_index(drop=True), y[i_val],
                   X_test, y_test, list(AMAZON_CATEGORICAL), [],
                   test_groups=count_groups(X_tr[acfg["group_col"]], X_test[acfg["group_col"]], acfg["rare_max_count"]),
                   meta={"sha256": info["sha256"]})


def synthetic_point_params(cfg: dict) -> dict:
    scfg = cfg["synthetic"]
    out = {}
    for name, over in cfg[cfg.get("points_key", "final_points")].items():
        out[name] = dict(scfg["null_check"]) if over == "null_check" else {**scfg["baseline"], **(over or {})}
    return out


def synthetic_tasks(cfg: dict):
    scfg = cfg["synthetic"]
    for name, gp in synthetic_point_params(cfg).items():
        for seed in scfg["seeds"]:
            d = generate(scfg["n_train"], scfg["n_val"], scfg["n_test"], seed=seed, **gp)
            tr, va, te = d["train"], d["val"], d["test"]
            cols = CAT_COLS + NUM_COLS
            yield Task("synthetic", name, seed, tr[cols], tr.y.to_numpy(), va[cols], va.y.to_numpy(),
                       te[cols], te.y.to_numpy(), list(CAT_COLS), list(NUM_COLS),
                       test_groups=count_groups(tr["c"], te["c"], scfg["rare_max_count"]),
                       p_true_test=te.p_true.to_numpy(), meta={"generator_params": gp})


def all_tasks(root: Path, cfg: dict, datasets=("adult", "synthetic")):
    if "adult" in datasets:
        yield from adult_tasks(root, cfg)
    if "amazon" in datasets:
        yield from amazon_tasks(root, cfg)
    if "synthetic" in datasets:
        yield from synthetic_tasks(cfg)


GROUPS = ("frequent", "rare", "unseen")


def emit_rows(task: Task, method: str, r: dict, extra: dict, rows: list, sub_rows: list) -> None:
    """Append per-split metrics (and synthetic test subgroups) for one fitted run."""
    from .pipeline import compute_metrics, score_run

    key = {**task.key, "method": method, **extra}
    for split, m in score_run(r, task.labels).items():
        rows.append({**key, "split": split, **m})
    if task.test_groups is not None:
        for g in GROUPS:
            mask = task.test_groups == g
            sub_rows.append({**key, "group": g, **compute_metrics(task.y_test[mask], r["preds"]["test"][mask])})


def emit_oracle(task: Task, rows: list, sub_rows: list) -> None:
    from .pipeline import compute_metrics

    if task.p_true_test is None:
        return
    key = {**task.key, "method": "oracle_p_true"}
    rows.append({**key, "split": "test", **compute_metrics(task.y_test, task.p_true_test)})
    for g in GROUPS:
        mask = task.test_groups == g
        sub_rows.append({**key, "group": g, **compute_metrics(task.y_test[mask], task.p_true_test[mask])})


def summarize(rows: list, by: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    metrics = ["roc_auc", "average_precision", "log_loss", "accuracy@0.5", "f1@0.5"]
    by = [b for b in by if b in df.columns]
    agg = df.groupby(by, dropna=False)[metrics].agg(["mean", "std", "count"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()
