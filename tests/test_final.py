"""Tests for the final-project additions: LOO / holdout encoders, base-rate prior,
multi-permutation ordered encoding, validation-based HGB iteration selection,
fixed-iteration CatBoost, config inheritance, and the label-noise audit."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from te.encoders import (HoldoutTargetEncoder, LeaveOneOutTargetEncoder, NaiveTargetEncoder,
                         OrderedTargetEncoder)
from te.pipeline import fit_predict_catboost, fit_predict_custom, score_run
from te.synthetic import generate
from te.utils import load_config

P, A = 0.5, 2.0
ROOT = Path(__file__).resolve().parents[1]
HGB = dict(max_iter=40, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=5,
           l2_regularization=0.0, early_stopping=False)
ENC = dict(prior=0.5, smoothing=10, oof_folds=5, ordered_permutations=1, holdout_frac=0.5)


def random_frame(n=300, k=12, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"c": rng.choice([f"L{i}" for i in range(k)], n),
                      "x": rng.normal(size=n)})
    y = rng.integers(0, 2, n)
    return X, y


# ---------------------------------------------------------------- leave-one-out
def test_loo_hand_computed():
    X = pd.DataFrame({"c": ["a", "a", "a", "b"]})
    y = np.array([1, 1, 0, 1])
    out = LeaveOneOutTargetEncoder(["c"], prior=P, smoothing=A).fit_transform(X, y)["c"].to_numpy()
    # a, own=1: others sum 1 of 2 -> (1+1)/(2+2)=0.5 ; a, own=0: others sum 2 of 2 -> (2+1)/4=0.75
    # b singleton: no other rows -> (0+1)/(0+2) = 0.5
    np.testing.assert_allclose(out, [0.5, 0.5, 0.75, 0.5])


def test_loo_encoding_decreases_with_own_label():
    """The leak: inside a category, positives always get a lower value than negatives."""
    X, y = random_frame(n=400, k=4)
    out = LeaveOneOutTargetEncoder(["c"], prior=P, smoothing=A).fit_transform(X, y)["c"].to_numpy()
    for lvl in X["c"].unique():
        m = (X["c"] == lvl).to_numpy()
        if 0 < y[m].sum() < m.sum():
            assert out[m & (y == 1)].max() < out[m & (y == 0)].min()


# ---------------------------------------------------------------- holdout
def test_holdout_masks_partition_and_are_label_independent():
    X, y = random_frame()
    e1 = HoldoutTargetEncoder(["c"], prior=P, smoothing=A, seed=5)
    e1.fit_transform(X, y)
    e2 = HoldoutTargetEncoder(["c"], prior=P, smoothing=A, seed=5)
    e2.fit_transform(X, 1 - y)
    assert not np.any(e1.stats_mask_ & e1.fit_mask_) and np.all(e1.stats_mask_ | e1.fit_mask_)
    np.testing.assert_array_equal(e1.fit_mask_, e2.fit_mask_)


def test_holdout_fit_rows_independent_of_all_fit_row_labels():
    X, y = random_frame()
    enc = HoldoutTargetEncoder(["c"], prior=P, smoothing=A, seed=5)
    base = enc.fit_transform(X, y)["c"].to_numpy()
    y2 = y.copy()
    y2[enc.fit_mask_] = 1 - y2[enc.fit_mask_]
    again = HoldoutTargetEncoder(["c"], prior=P, smoothing=A, seed=5).fit_transform(X, y2)["c"].to_numpy()
    np.testing.assert_allclose(base[enc.fit_mask_], again[enc.fit_mask_])


def test_holdout_inference_mapping_uses_stats_part_only():
    X, y = random_frame()
    enc = HoldoutTargetEncoder(["c"], prior=P, smoothing=A, seed=5)
    enc.fit_transform(X, y)
    ref = NaiveTargetEncoder(["c"], prior=P, smoothing=A)
    ref.fit_transform(X[enc.stats_mask_], y[enc.stats_mask_])
    pd.testing.assert_frame_equal(enc.transform(X), ref.transform(X))


def test_holdout_pipeline_fits_on_fit_rows_only():
    X, y = random_frame(n=400)
    r = fit_predict_custom("holdout_te", X, y, {"test": X}, ["c"], ["x"], ENC, HGB, seed=1)
    assert len(r["preds"]["train_resub"]) == r["train_fit_mask"].sum() == 200
    labels = {"train_resub": y, "train_infer": y, "test": y}
    assert score_run(r, labels)["train_resub"]["n"] == 200


# ---------------------------------------------------------------- prior / permutations
def test_base_rate_prior_resolved_from_training_labels():
    X, y = random_frame()
    enc = OrderedTargetEncoder(["c"], prior="base_rate", smoothing=A, seed=0)
    enc.fit_transform(X, y)
    assert enc.prior == pytest.approx(y.mean())
    unseen = enc.transform(pd.DataFrame({"c": ["never_seen"]}))["c"].iloc[0]
    assert unseen == pytest.approx(y.mean())


def test_multi_permutation_ordered_still_ignores_own_label():
    X, y = random_frame(n=200, k=6)
    enc = OrderedTargetEncoder(["c"], prior=P, smoothing=A, seed=2, n_permutations=4)
    base = enc.fit_transform(X, y)["c"].to_numpy()
    for i in (0, 17, 99):
        y2 = y.copy()
        y2[i] = 1 - y2[i]
        out = OrderedTargetEncoder(["c"], prior=P, smoothing=A, seed=2, n_permutations=4).fit_transform(X, y2)
        assert out["c"].iloc[i] == pytest.approx(base[i])


# ---------------------------------------------------------------- stopping rules
def test_hgb_valsel_matches_refit_at_selected_iteration():
    X, y = random_frame(n=600, k=8, seed=3)
    Xv, yv = random_frame(n=300, k=8, seed=4)
    r = fit_predict_custom("oof_te", X, y, {"val": Xv}, ["c"], ["x"], ENC, HGB, seed=0, val_select=(Xv, yv))
    assert 1 <= r["n_iter"] <= r["max_iter"] == 40
    refit = fit_predict_custom("oof_te", X, y, {"val": Xv}, ["c"], ["x"], ENC,
                               {**HGB, "max_iter": r["n_iter"]}, seed=0)
    np.testing.assert_allclose(r["preds"]["val"], refit["preds"]["val"], rtol=1e-10, atol=1e-12)


def test_catboost_fixed_iterations_uses_all_trees():
    X, y = random_frame(n=300, k=6)
    params = dict(iterations=15, learning_rate=0.1, depth=3, boosting_type="Plain",
                  thread_count=1, use_best_model=False)
    r = fit_predict_catboost(X, y, X, y, {"test": X}, ["c"], ["x"], params, seed=0)
    assert r["tree_count"] == 15 and r["n_iter"] == 15


# ---------------------------------------------------------------- label-noise audit
GEN = dict(n_levels=200, zipf_s=1.0, cat_effect_sd=1.5, num_coef=1.0, intercept=-0.5,
           unseen_frac=0.0, noise_cat_levels=50)


def _gen(noise, seed=7):
    return generate(2000, 1000, 1000, label_noise=noise, seed=seed, **GEN)


def test_noise_leaves_features_and_test_labels_unchanged():
    clean, noisy = _gen(0.0), _gen(0.3)
    for s in ("train", "val", "test"):
        pd.testing.assert_frame_equal(clean[s].drop(columns="y"), noisy[s].drop(columns="y"))
    np.testing.assert_array_equal(clean["test"].y, noisy["test"].y)


def test_noise_flips_are_nested_and_at_expected_rate():
    clean = _gen(0.0)
    flipped = {}
    for q in (0.1, 0.2, 0.4):
        d = _gen(q)
        flipped[q] = np.concatenate([(d[s].y != clean[s].y).to_numpy() for s in ("train", "val")])
        assert abs(flipped[q].mean() - q) < 0.03
    assert np.all(flipped[0.2][flipped[0.1]]) and np.all(flipped[0.4][flipped[0.2]])


# ---------------------------------------------------------------- config
def test_final_config_inherits_frozen_full_config():
    full, final = load_config(ROOT / "configs/full.yaml"), load_config(ROOT / "configs/final.yaml")
    for k in ("seeds", "encoder", "hgb", "catboost", "synthetic"):
        assert final[k] == full[k]
    assert "ablation" in final and "encoder_variants" in final


# ---------------------------------------------------------------- Amazon (item 6)
def test_amazon_loader_checksum_and_schema():
    from te.data import AMAZON_CATEGORICAL, load_amazon
    df, info = load_amazon(ROOT / "data" / "raw")
    assert info["rows"] == 32769 and 0.94 < info["pos_rate"] < 0.95
    assert all(pd.api.types.is_string_dtype(df[c]) for c in AMAZON_CATEGORICAL)
    assert info["n_levels"]["RESOURCE"] == 7518


def test_amazon_test_split_fixed_and_disjoint_across_seeds():
    from te.experiments import amazon_tasks
    cfg = {**load_config(ROOT / "configs/final.yaml"), "seeds": [1, 2]}
    t1, t2 = list(amazon_tasks(ROOT, cfg))
    pd.testing.assert_frame_equal(t1.X_test, t2.X_test)          # same test set for every seed
    assert not t1.X_val.equals(t2.X_val)                          # validation redrawn per seed
    assert len(t1.X_tr) + len(t1.X_val) + len(t1.X_test) == 32769
    assert t1.num_cols == [] and set(t1.test_groups) <= {"frequent", "rare", "unseen"}


def test_pipeline_runs_without_numeric_columns():
    X, y = random_frame(n=300)
    r = fit_predict_custom("ordered_te", X[["c"]], y, {"test": X[["c"]]}, ["c"], [], ENC, HGB, seed=0)
    assert np.isfinite(r["preds"]["test"]).all()


# ---------------------------------------------------------------- noise placement (prof feedback 11/20)
def test_clean_validation_option_flips_only_training_labels():
    clean = _gen(0.0)
    noisy_val = generate(2000, 1000, 1000, label_noise=0.3, seed=7, **GEN)
    clean_val = generate(2000, 1000, 1000, label_noise=0.3, seed=7, noise_in_val=False, **GEN)
    # validation and test labels are exactly the clean labels
    np.testing.assert_array_equal(clean_val["val"].y, clean["val"].y)
    np.testing.assert_array_equal(clean_val["test"].y, clean["test"].y)
    # training labels are flipped on exactly the same rows as in the noisy-validation version
    np.testing.assert_array_equal(clean_val["train"].y, noisy_val["train"].y)
    assert abs((clean_val["train"].y != clean["train"].y).mean() - 0.3) < 0.03
    # features are identical in all versions
    for s in ("train", "val", "test"):
        pd.testing.assert_frame_equal(clean_val[s].drop(columns="y"), noisy_val[s].drop(columns="y"))


def test_noisy_training_labels_feed_encoder_and_model_identically():
    """The same (noisy) label vector must reach both the encoder statistics and the HGB targets."""
    import te.pipeline as pl
    d = generate(2000, 1000, 1000, label_noise=0.3, seed=7, noise_in_val=False, **GEN)
    X, y = d["train"][["c", "c_noise", "x1", "x2"]], d["train"].y.to_numpy()
    seen = {}
    orig_fit = pl.HistGradientBoostingClassifier.fit

    def spy_fit(self, Z, yy, *a, **k):
        seen["model_y"] = np.asarray(yy).copy()
        return orig_fit(self, Z, yy, *a, **k)

    pl.HistGradientBoostingClassifier.fit = spy_fit
    try:
        r = fit_predict_custom("naive_te", X, y, {"test": X}, ["c", "c_noise"], ["x1", "x2"], ENC, HGB, seed=0)
    finally:
        pl.HistGradientBoostingClassifier.fit = orig_fit
    np.testing.assert_array_equal(seen["model_y"], y)                       # model targets = noisy labels
    ref = NaiveTargetEncoder(["c", "c_noise"], prior=0.5, smoothing=10).fit_transform(X, y)
    pd.testing.assert_frame_equal(r["train_encoding"], ref)                  # encoder stats = same noisy labels
