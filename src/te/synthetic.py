"""Synthetic binary-classification data with a known categorical mechanism.

Generative model (per row):
    c       ~ long-tailed categorical over n_levels levels, P(level k) ∝ 1/(k+1)^zipf_s
    b_c     ~ N(0, cat_effect_sd^2)                      (true per-level effect)
    x1, x2  ~ N(0, 1)                                    (x1 has signal num_coef, x2 is noise)
    c_noise ~ uniform over noise_cat_levels, independent of y (a high-cardinality distractor)
    logit   = intercept + b_c + num_coef * x1
    y_clean ~ Bernoulli(sigmoid(logit))

Label noise: train and validation labels are flipped independently with prob label_noise;
TEST labels are left clean so test metrics measure how well the true signal was recovered.
With noise_in_val=False only TRAIN labels are flipped (validation stays clean, as in the
proposal). The random draws are identical either way, so the flipped training rows are the same.

Unseen categories: in val and test, a fraction unseen_frac of rows is reassigned to brand-new
levels "NEW_j" (drawn uniformly from a pool of n_levels new levels) with their own effects
b ~ N(0, cat_effect_sd^2). Their labels follow the same mechanism, so the category effect is
real but cannot be learned from training data; only x1 is a transferable signal for them
(x1 is independent of the category).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CAT_COLS = ["c", "c_noise"]
NUM_COLS = ["x1", "x2"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate(n_train, n_val, n_test, n_levels, zipf_s, cat_effect_sd, num_coef, intercept,
             label_noise, unseen_frac, noise_cat_levels, seed, noise_in_val=True):
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    w = 1.0 / np.arange(1, n_levels + 1) ** zipf_s
    level_idx = rng.choice(n_levels, size=n, p=w / w.sum())
    effects = rng.normal(0, cat_effect_sd, n_levels) if cat_effect_sd > 0 else np.zeros(n_levels)
    b = effects[level_idx]
    cats = np.array([f"L{k}" for k in level_idx], dtype=object)

    split = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
    is_eval = split != "train"
    new_mask = is_eval & (rng.random(n) < unseen_frac)
    new_effects = rng.normal(0, cat_effect_sd, n_levels) if cat_effect_sd > 0 else np.zeros(n_levels)
    new_idx = rng.integers(0, n_levels, n)
    cats[new_mask] = np.array([f"NEW_{k}" for k in new_idx[new_mask]], dtype=object)
    b = np.where(new_mask, new_effects[new_idx], b)

    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    c_noise = np.array([f"N{k}" for k in rng.integers(0, noise_cat_levels, n)], dtype=object)
    p_true = _sigmoid(intercept + b + num_coef * x1)
    y_clean = (rng.random(n) < p_true).astype(int)
    noisy_split = (split == "train") | ((split == "val") & bool(noise_in_val))
    flip = (rng.random(n) < label_noise) & noisy_split
    y = np.where(flip, 1 - y_clean, y_clean)

    df = pd.DataFrame({"c": cats, "c_noise": c_noise, "x1": x1, "x2": x2,
                       "y": y, "p_true": p_true, "split": split})
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return parts


def count_groups(train_cats: pd.Series, eval_cats: pd.Series, rare_max: int) -> np.ndarray:
    """Label each eval row unseen / rare / frequent using TRAINING counts only."""
    counts = train_cats.value_counts()
    k = counts.reindex(eval_cats.to_numpy()).fillna(0).to_numpy()
    return np.where(k == 0, "unseen", np.where(k <= rare_max, "rare", "frequent"))
