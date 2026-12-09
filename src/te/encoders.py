"""Educational target encoders with explicit training vs inference behaviour.

All encoders share the smoothed formula for a category c:

    enc(c) = (sum_y_c + a * p) / (count_c + a)

with a fixed prior p (default 0.5) and smoothing strength a (default 10).

API contract (identical for all three classes):
* ``fit_transform(X, y)`` -> encodings for the TRAINING rows (method-specific, see below)
  and stores a full-training mapping.
* ``transform(X)`` -> encodings for EVALUATION rows using the stored full-training mapping.
  It deliberately has no ``y`` argument: evaluation labels can never enter this path.

Training encodings by method:
* NaiveTargetEncoder:   full-training statistics, *including the row's own label*.
* OOFTargetEncoder:     statistics from the other K-1 folds only.
* OrderedTargetEncoder: statistics from rows strictly earlier in a random permutation.
* LeaveOneOutTargetEncoder: statistics from all other rows (leaks own label; paper Sec. 3.2).
* HoldoutTargetEncoder: statistics from a held-out half; model fitted on the other half (fit_mask_).

``prior`` may be the string "base_rate" (training-label mean) instead of a number.

Common behaviour: unseen categories -> p; NaN/None -> the explicit level "__MISSING__"
(treated like any other category); outputs are finite floats; output index equals
input index and columns keep their original names. Values are pulled out with
``.to_numpy()`` so no pandas index alignment can silently reorder rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

MISSING_TOKEN = "__MISSING__"


def _as_str_array(col: pd.Series) -> np.ndarray:
    arr = col.to_numpy(dtype=object, na_value=None).copy()
    arr[pd.isna(arr)] = MISSING_TOKEN
    return arr.astype(str)


def _as_binary_labels(y, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    if y.shape[0] != n:
        raise ValueError(f"y has {y.shape[0]} rows but X has {n}")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("y must be binary 0/1 without missing values")
    return y


def _smoothed(sum_y, count, a: float, p: float) -> np.ndarray:
    sum_y, count = np.asarray(sum_y, float), np.asarray(count, float)
    denom = count + a
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (sum_y + a * p) / denom
    return np.where(denom > 0, out, p)  # a=0 and no data -> prior


def _category_stats(cats: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"c": cats, "y": y}).groupby("c")["y"].agg(["sum", "count"])


class _BaseTargetEncoder:
    """``prior`` is a float, or the string "base_rate" = mean of the training labels.

    "base_rate" is resolved inside fit_transform from the training labels only. It includes
    each row's own label with weight 1/n (negligible: 1/26,048 on Adult), which is documented
    rather than cross-fitted.
    """

    def __init__(self, cols, prior=0.5, smoothing: float = 10.0, seed: int = 0):
        self.cols = list(cols)
        self.prior_spec = prior
        self.prior = 0.5 if prior == "base_rate" else float(prior)
        self.smoothing = float(smoothing)
        self.seed = seed

    def _resolve_prior(self, y: np.ndarray) -> None:
        if self.prior_spec == "base_rate":
            self.prior = float(np.mean(y))

    # ---- shared helpers -------------------------------------------------------
    def _check_X(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.cols if c not in X.columns]
        if missing:
            raise KeyError(f"columns not in X: {missing}")

    def _mapping(self, cats: np.ndarray, y: np.ndarray) -> pd.Series:
        st = _category_stats(cats, y)
        return pd.Series(_smoothed(st["sum"], st["count"], self.smoothing, self.prior), index=st.index)

    def _apply(self, mapping: pd.Series, cats: np.ndarray) -> np.ndarray:
        vals = mapping.reindex(cats).to_numpy(dtype=float)
        return np.where(np.isnan(vals), self.prior, vals)  # unseen -> prior

    def _fit_full(self, X: pd.DataFrame, y: np.ndarray) -> None:
        self.mapping_ = {c: self._mapping(_as_str_array(X[c]), y) for c in self.cols}
        self.n_train_ = len(X)

    # ---- public API -----------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Inference encoding with the full-training mapping. No labels accepted."""
        self._check_X(X)
        out = {c: self._apply(self.mapping_[c], _as_str_array(X[c])) for c in self.cols}
        return pd.DataFrame(out, index=X.index, columns=self.cols)

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError


class NaiveTargetEncoder(_BaseTargetEncoder):
    """Self-contaminated baseline: each training row sees statistics that include its own label."""

    name = "naive_te"

    def fit_transform(self, X, y):
        self._check_X(X)
        y = _as_binary_labels(y, len(X))
        self._resolve_prior(y)
        self._fit_full(X, y)
        return self.transform(X)


class OOFTargetEncoder(_BaseTargetEncoder):
    """K-fold cross-fitting: rows in fold k are encoded from folds != k.

    Fold assignment uses shuffled KFold (depends only on n and seed, never on y), so
    changing labels inside fold k cannot change fold k's encodings.
    """

    name = "oof_te"

    def __init__(self, cols, prior=0.5, smoothing=10.0, seed=0, n_folds: int = 5):
        super().__init__(cols, prior, smoothing, seed)
        self.n_folds = n_folds

    def fit_transform(self, X, y):
        self._check_X(X)
        y = _as_binary_labels(y, len(X))
        self._resolve_prior(y)
        n = len(X)
        self.fold_ids_ = np.empty(n, dtype=int)
        out = {c: np.empty(n, dtype=float) for c in self.cols}
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        cats = {c: _as_str_array(X[c]) for c in self.cols}
        for k, (fit_idx, enc_idx) in enumerate(kf.split(np.zeros(n))):
            self.fold_ids_[enc_idx] = k
            for c in self.cols:
                m = self._mapping(cats[c][fit_idx], y[fit_idx])
                out[c][enc_idx] = self._apply(m, cats[c][enc_idx])
        self._fit_full(X, y)  # separate mapping used only by transform()
        return pd.DataFrame(out, index=X.index, columns=self.cols)


class OrderedTargetEncoder(_BaseTargetEncoder):
    """Ordered *prefix* target encoding (inspired by, but not a reimplementation of, CatBoost).

    For a label-independent random permutation, row i gets
        (sum of y over earlier same-category rows + a*p) / (number of such rows + a)
    i.e. the encoding is emitted *before* row i's own label is added. The first
    occurrence of a category therefore receives exactly p. Results are written back
    in the original row order. With n_permutations > 1 the encodings are averaged.
    """

    name = "ordered_te"

    def __init__(self, cols, prior=0.5, smoothing=10.0, seed=0, n_permutations: int = 1):
        super().__init__(cols, prior, smoothing, seed)
        self.n_permutations = n_permutations

    def _one_permutation(self, cats: np.ndarray, y: np.ndarray, perm: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame({"c": cats[perm], "y": y[perm]})
        g = frame.groupby("c", sort=False)["y"]
        prefix_count = g.cumcount().to_numpy()             # rows strictly before, same category
        prefix_sum = g.cumsum().to_numpy() - y[perm]      # inclusive cumsum minus own label
        enc_perm = _smoothed(prefix_sum, prefix_count, self.smoothing, self.prior)
        enc = np.empty_like(enc_perm)
        enc[perm] = enc_perm                              # restore original row order
        return enc

    def fit_transform(self, X, y):
        self._check_X(X)
        y = _as_binary_labels(y, len(X))
        self._resolve_prior(y)
        rng = np.random.default_rng(self.seed)
        self.permutations_ = [rng.permutation(len(X)) for _ in range(self.n_permutations)]
        out = {}
        for c in self.cols:
            cats = _as_str_array(X[c])
            out[c] = np.mean([self._one_permutation(cats, y, p) for p in self.permutations_], axis=0)
        self._fit_full(X, y)
        return pd.DataFrame(out, index=X.index, columns=self.cols)


class LeaveOneOutTargetEncoder(_BaseTargetEncoder):
    """Leave-one-out TS (Prokhorenkova et al. 2018, Sec. 3.2): each training row is encoded
    from all OTHER training rows of its category:

        (sum_y_c - y_i + a*p) / (count_c - 1 + a)

    Within a category the encoding is a strictly decreasing function of the row's own label,
    so it leaks the label (the paper's motivating failure case). Inference uses the full mapping.
    """

    name = "loo_te"

    def fit_transform(self, X, y):
        self._check_X(X)
        y = _as_binary_labels(y, len(X))
        self._resolve_prior(y)
        out = {}
        for c in self.cols:
            cats = _as_str_array(X[c])
            st = _category_stats(cats, y)
            s = st["sum"].reindex(cats).to_numpy(float) - y
            n = st["count"].reindex(cats).to_numpy(float) - 1.0
            out[c] = _smoothed(s, n, self.smoothing, self.prior)
        self._fit_full(X, y)
        return pd.DataFrame(out, index=X.index, columns=self.cols)


class HoldoutTargetEncoder(_BaseTargetEncoder):
    """Holdout TS (Prokhorenkova et al. 2018, Sec. 3.2): split training rows once into a
    statistics part D0 and a fitting part D1 (seeded, label-independent). Rows in D1 are
    encoded with D0 statistics only; the model must be fitted on D1 rows only (exposed as
    ``fit_mask_``). Inference also uses the D0 mapping, so training and inference encodings
    come from the same statistics. Cost: the model sees only (1 - holdout_frac) of the rows
    and the statistics only holdout_frac of them.
    """

    name = "holdout_te"

    def __init__(self, cols, prior=0.5, smoothing=10.0, seed=0, holdout_frac: float = 0.5):
        super().__init__(cols, prior, smoothing, seed)
        self.holdout_frac = holdout_frac

    def fit_transform(self, X, y):
        self._check_X(X)
        y = _as_binary_labels(y, len(X))
        self._resolve_prior(y)
        n = len(X)
        rng = np.random.default_rng(self.seed)
        stats_mask = np.zeros(n, dtype=bool)
        stats_mask[rng.permutation(n)[: int(round(self.holdout_frac * n))]] = True
        self.stats_mask_, self.fit_mask_ = stats_mask, ~stats_mask
        self.mapping_ = {c: self._mapping(_as_str_array(X[c])[stats_mask], y[stats_mask]) for c in self.cols}
        self.n_train_ = int(stats_mask.sum())
        # all rows are encoded with the D0 mapping; D0 rows' own encodings include their own
        # label, which is why they are excluded from model fitting via fit_mask_.
        return self.transform(X)


ENCODERS = {cls.name: cls for cls in (NaiveTargetEncoder, OOFTargetEncoder, OrderedTargetEncoder,
                                      LeaveOneOutTargetEncoder, HoldoutTargetEncoder)}


def make_encoder(name: str, cols, enc_cfg: dict, seed: int):
    kw = dict(prior=enc_cfg["prior"], smoothing=enc_cfg["smoothing"], seed=seed)
    if name == "oof_te":
        kw["n_folds"] = enc_cfg["oof_folds"]
    if name == "ordered_te":
        kw["n_permutations"] = enc_cfg["ordered_permutations"]
    if name == "holdout_te":
        kw["holdout_frac"] = enc_cfg.get("holdout_frac", 0.5)
    return ENCODERS[name](cols, **kw)
