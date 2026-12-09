"""Shared fitting / prediction / metric code used by the Adult and synthetic runners.

Leakage controls enforced here:
* ``fit_predict_custom`` receives only (X_train, y_train) plus unlabeled evaluation frames.
* ``fit_predict_catboost`` additionally receives (X_val, y_val) for early stopping;
  test labels are never passed to either function.
* Numeric imputation is fitted on the training partition only.
* The target column name is asserted absent from every predictor list.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, roc_auc_score

from .encoders import make_encoder

CUSTOM_METHODS = ["naive_te", "oof_te", "ordered_te"]
ALL_METHODS = CUSTOM_METHODS + ["catboost"]


def assert_no_target(cat_cols, num_cols, target=("income", "ACTION", "y")) -> None:
    feats = list(cat_cols) + list(num_cols)
    targets = (target,) if isinstance(target, str) else target
    assert not set(targets) & set(feats), f"a target column {targets} found among predictors"
    assert len(set(feats)) == len(feats), "duplicate predictor names"


class NumericImputer:
    """Median imputation fitted on training rows only; returns a new frame."""

    def __init__(self, cols):
        self.cols = list(cols)

    def fit(self, X):
        if self.cols:  # Amazon has no numeric columns
            self.imp_ = SimpleImputer(strategy="median").fit(X[self.cols].to_numpy(float))
        return self

    def transform(self, X):
        out = X.copy()
        if self.cols:
            out[self.cols] = self.imp_.transform(X[self.cols].to_numpy(float))
        return out


def make_hgb(cfg: dict, seed: int) -> HistGradientBoostingClassifier:
    params = dict(cfg)
    assert params.get("early_stopping") is False, "internal early stopping must stay disabled"
    return HistGradientBoostingClassifier(random_state=seed, **params)


def _staged_proba_at(model, Z, k: int) -> np.ndarray:
    """P(y=1) of an HGB model truncated to its first k iterations."""
    for i, p in enumerate(model.staged_predict_proba(Z), start=1):
        if i == k:
            return p[:, 1]
    raise ValueError(f"model has fewer than {k} iterations")


def fit_predict_custom(method, X_train, y_train, eval_sets: dict, cat_cols, num_cols,
                       enc_cfg: dict, hgb_cfg: dict, seed: int, val_select=None) -> dict:
    """Encode with a custom target encoder, then fit the shared HGB classifier.

    ``eval_sets`` maps a name to an *unlabeled* feature frame. Returns predicted
    probabilities and timings. Two training-row predictions are produced:
      * ``train_resub``: on the actual training encodings the model was fitted on;
      * ``train_infer``: on training rows re-encoded with the full-training inference mapping.

    ``val_select=(X_val, y_val)``: HGB is fitted for ``hgb_cfg['max_iter']`` iterations, then
    the iteration count minimising VALIDATION log loss is selected and every prediction uses
    the model truncated there. This mirrors CatBoost's external-validation early stopping
    (use_best_model) without HGB's internal split. The encoder never sees validation labels.

    Encoders with a ``fit_mask_`` (holdout TS) are fitted on the masked training rows only;
    ``train_resub`` then covers those rows and ``train_fit_mask`` is returned for scoring.
    """
    assert_no_target(cat_cols, num_cols)
    imputer = NumericImputer(num_cols).fit(X_train)
    enc = make_encoder(method, cat_cols, enc_cfg, seed)
    y_train = np.asarray(y_train)

    t0 = time.perf_counter()
    tr_enc = enc.fit_transform(X_train, y_train)
    t_enc = time.perf_counter() - t0
    feats = list(cat_cols) + list(num_cols)
    fit_mask = getattr(enc, "fit_mask_", None)

    def design(X, encoded):
        Xn = imputer.transform(X)
        return np.column_stack([encoded[cat_cols].to_numpy(float),
                                Xn[list(num_cols)].to_numpy(float).reshape(len(X), len(num_cols))])

    Z_train = design(X_train, tr_enc)
    Z_fit, y_fit = (Z_train, y_train) if fit_mask is None else (Z_train[fit_mask], y_train[fit_mask])
    model = make_hgb(hgb_cfg, seed)
    t0 = time.perf_counter()
    model.fit(Z_fit, y_fit)
    t_fit = time.perf_counter() - t0

    n_iter, val_curve = int(model.n_iter_), None
    if val_select is not None:
        X_v, y_v = val_select
        Z_v = design(X_v, enc.transform(X_v))
        y_v = np.asarray(y_v)
        val_curve = [log_loss(y_v, np.clip(p[:, 1], 1e-15, 1 - 1e-15), labels=[0, 1])
                     for p in model.staged_predict_proba(Z_v)]
        n_iter = int(np.argmin(val_curve)) + 1
    predict = (lambda Z: model.predict_proba(Z)[:, 1]) if val_select is None \
        else (lambda Z: _staged_proba_at(model, Z, n_iter))

    preds, t_transform, t_pred = {}, {}, {}
    preds["train_resub"] = predict(Z_fit)
    named = {"train_infer": X_train, **eval_sets}
    encoded_eval = {}
    for name, X in named.items():
        t0 = time.perf_counter()
        e = enc.transform(X)
        t_transform[name] = time.perf_counter() - t0
        encoded_eval[name] = e
        Z = design(X, e)
        t0 = time.perf_counter()
        preds[name] = predict(Z)
        t_pred[name] = time.perf_counter() - t0
    assert all(np.isfinite(e.to_numpy()).all() for e in encoded_eval.values())
    return {
        "preds": preds, "encoder": enc, "train_encoding": tr_enc, "features": feats,
        "train_fit_mask": fit_mask,
        "timing": {"encode_fit_transform_s": t_enc, "encode_transform_s": t_transform,
                   "model_fit_s": t_fit, "predict_s": t_pred},
        "model_params": model.get_params(), "n_iter": n_iter, "max_iter": int(model.n_iter_),
        "val_logloss_curve_min": None if val_curve is None else float(min(val_curve)),
    }


def score_run(r: dict, labels: dict) -> dict:
    """Metrics per prediction split; handles holdout encoders whose resub covers a subset."""
    out = {}
    for split, p in r["preds"].items():
        y = labels[split]
        if split == "train_resub" and r.get("train_fit_mask") is not None:
            y = np.asarray(y)[r["train_fit_mask"]]
        out[split] = compute_metrics(y, p)
    return out


def label_hash(y) -> str:
    """Short fingerprint of a label vector, logged per run to audit that all methods saw identical labels."""
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(np.asarray(y, dtype=np.int8)).tobytes()).hexdigest()[:16]


def fit_predict_catboost(X_train, y_train, X_val, y_val, eval_sets: dict, cat_cols, num_cols,
                         cb_cfg: dict, seed: int) -> dict:
    """Official CatBoost on raw categorical columns (no manual target encoding).

    The external validation partition is used for early stopping only. Its internal
    categorical statistics are computed inside fit(), so encoding time is part of model_fit_s.
    """
    from catboost import CatBoostClassifier, Pool

    assert_no_target(cat_cols, num_cols)
    imputer = NumericImputer(num_cols).fit(X_train)
    feats = list(cat_cols) + list(num_cols)
    prep = lambda X: imputer.transform(X)[feats]
    params = dict(cb_cfg)
    params.update(random_seed=seed, task_type="CPU", verbose=0, allow_writing_files=False,
                  loss_function="Logloss", eval_metric="Logloss")
    model = CatBoostClassifier(**params)
    tr_pool = Pool(prep(X_train), np.asarray(y_train), cat_features=list(cat_cols))
    val_pool = Pool(prep(X_val), np.asarray(y_val), cat_features=list(cat_cols))
    t0 = time.perf_counter()
    # with use_best_model=False and no od_type this is a fixed-iteration run; the eval set
    # is then only monitored, it does not change the model.
    model.fit(tr_pool, eval_set=val_pool)
    t_fit = time.perf_counter() - t0
    early = bool(params.get("use_best_model", True)) or params.get("od_type") is not None

    preds, t_pred = {}, {}
    for name, X in {"train_infer": X_train, **eval_sets}.items():
        t0 = time.perf_counter()
        preds[name] = model.predict_proba(Pool(prep(X), cat_features=list(cat_cols)))[:, 1]
        t_pred[name] = time.perf_counter() - t0
    return {
        "preds": preds, "features": feats,
        "timing": {"encode_fit_transform_s": None, "encode_transform_s": None,
                   "model_fit_s": t_fit, "predict_s": t_pred,
                   "note": "CatBoost categorical encoding happens inside fit/predict; included in model_fit_s / predict_s"},
        "model_params": model.get_all_params(),
        "n_iter": (int(model.get_best_iteration() + 1) if early and model.get_best_iteration() is not None
                   else int(model.tree_count_)),
        "tree_count": int(model.tree_count_),
    }


def compute_metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "pos_rate": float(y.mean()) if len(y) else np.nan}
    if len(y) == 0:
        return {**out, "roc_auc": np.nan, "average_precision": np.nan, "log_loss": np.nan,
                "accuracy@0.5": np.nan, "f1@0.5": np.nan, "na_reason": "empty subgroup"}
    if len(np.unique(y)) < 2:
        out.update(roc_auc=np.nan, average_precision=np.nan, na_reason="only one class present")
    else:
        out.update(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p), na_reason="")
    yhat = (p >= threshold).astype(int)
    out.update({"log_loss": log_loss(y, p, labels=[0, 1]), "accuracy@0.5": accuracy_score(y, yhat),
                "f1@0.5": f1_score(y, yhat, zero_division=0)})
    return out
