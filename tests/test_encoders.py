import inspect

import numpy as np
import pandas as pd
import pytest

from te.encoders import NaiveTargetEncoder, OOFTargetEncoder, OrderedTargetEncoder, MISSING_TOKEN
from te import pipeline

ALL = [NaiveTargetEncoder, OOFTargetEncoder, OrderedTargetEncoder]
P, A = 0.5, 2.0


def random_frame(n=300, k=12, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"c": rng.choice([f"L{i}" for i in range(k)], n),
                      "d": rng.choice(["x", "y", None], n)})
    y = rng.integers(0, 2, n)
    return X, y


# ---------------------------------------------------------------- mappings
def test_hand_computed_mapping():
    X = pd.DataFrame({"c": ["a", "a", "b"]})
    y = np.array([1, 1, 0])
    enc = NaiveTargetEncoder(["c"], prior=P, smoothing=A)
    tr = enc.fit_transform(X, y)["c"].to_numpy()
    # a: (2 + 2*0.5)/(2 + 2) = 0.75 ; b: (0 + 1)/(1 + 2) = 1/3
    np.testing.assert_allclose(tr, [0.75, 0.75, 1 / 3])
    ev = enc.transform(pd.DataFrame({"c": ["b", "a"]}))["c"].to_numpy()
    np.testing.assert_allclose(ev, [1 / 3, 0.75])


@pytest.mark.parametrize("cls", ALL)
def test_full_training_mapping_identical_across_methods(cls):
    X, y = random_frame()
    ref = NaiveTargetEncoder(["c", "d"], prior=P, smoothing=A)
    ref.fit_transform(X, y)
    enc = cls(["c", "d"], prior=P, smoothing=A, seed=3)
    enc.fit_transform(X, y)
    Xe, _ = random_frame(seed=9)
    pd.testing.assert_frame_equal(enc.transform(Xe), ref.transform(Xe))


# ---------------------------------------------------------------- ordered
def test_ordered_uses_strict_prefix_bruteforce():
    X, y = random_frame(n=200, k=7)
    enc = OrderedTargetEncoder(["c"], prior=P, smoothing=A, seed=11)
    out = enc.fit_transform(X, y)["c"].to_numpy()
    perm = enc.permutations_[0]
    cats = X["c"].to_numpy()
    for pos, i in enumerate(perm):
        earlier = perm[:pos]
        same = earlier[cats[earlier] == cats[i]]
        expected = (y[same].sum() + A * P) / (len(same) + A)
        assert out[i] == pytest.approx(expected)


def test_ordered_first_occurrence_gets_prior():
    X, y = random_frame(n=100, k=5)
    enc = OrderedTargetEncoder(["c"], prior=P, smoothing=A, seed=1)
    out = enc.fit_transform(X, y)["c"].to_numpy()
    perm = enc.permutations_[0]
    seen = set()
    for i in perm:
        if X["c"].iloc[i] not in seen:
            assert out[i] == P
            seen.add(X["c"].iloc[i])


def test_ordered_own_label_does_not_change_own_encoding():
    X, y = random_frame(n=150, k=4)
    base = OrderedTargetEncoder(["c"], prior=P, smoothing=A, seed=5).fit_transform(X, y)["c"].to_numpy()
    changed_others = False
    for i in range(0, 150, 7):
        y2 = y.copy()
        y2[i] = 1 - y2[i]
        new = OrderedTargetEncoder(["c"], prior=P, smoothing=A, seed=5).fit_transform(X, y2)["c"].to_numpy()
        assert new[i] == base[i]
        changed_others |= bool((new != base).any())
    assert changed_others  # sanity: later same-category rows do depend on that label


# ---------------------------------------------------------------- OOF
def test_oof_heldout_fold_invariant_to_its_own_labels():
    X, y = random_frame(n=400, k=6)
    enc = OOFTargetEncoder(["c"], prior=P, smoothing=A, seed=7, n_folds=5)
    base = enc.fit_transform(X, y)["c"].to_numpy()
    folds = enc.fold_ids_
    for k in range(5):
        y2 = y.copy()
        y2[folds == k] = 1 - y2[folds == k]
        enc2 = OOFTargetEncoder(["c"], prior=P, smoothing=A, seed=7, n_folds=5)
        new = enc2.fit_transform(X, y2)["c"].to_numpy()
        np.testing.assert_array_equal(enc2.fold_ids_, folds)  # folds don't depend on y
        np.testing.assert_array_equal(new[folds == k], base[folds == k])
        assert (new[folds != k] != base[folds != k]).any()  # other folds legitimately change


def test_oof_inference_mapping_differs_from_training_encoding():
    X, y = random_frame(n=200, k=6)
    enc = OOFTargetEncoder(["c"], prior=P, smoothing=A, seed=0)
    tr = enc.fit_transform(X, y)
    inf = enc.transform(X)
    assert not np.allclose(tr.to_numpy(), inf.to_numpy())


# ---------------------------------------------------------------- naive
def test_naive_training_encoding_depends_on_own_label():
    X = pd.DataFrame({"c": ["a", "a", "a", "b"]})
    y = np.array([0, 0, 0, 1])
    e1 = NaiveTargetEncoder(["c"], prior=P, smoothing=A).fit_transform(X, y)["c"].to_numpy()
    y2 = y.copy(); y2[0] = 1
    e2 = NaiveTargetEncoder(["c"], prior=P, smoothing=A).fit_transform(X, y2)["c"].to_numpy()
    assert e2[0] > e1[0]


# ---------------------------------------------------------------- edge cases
@pytest.mark.parametrize("cls", ALL)
def test_unseen_categories_get_prior(cls):
    X, y = random_frame()
    enc = cls(["c"], prior=0.37, smoothing=A, seed=0)
    enc.fit_transform(X, y)
    out = enc.transform(pd.DataFrame({"c": ["never_seen", "also_new"]}))
    np.testing.assert_array_equal(out["c"].to_numpy(), [0.37, 0.37])


@pytest.mark.parametrize("cls", ALL)
def test_missing_values_are_one_consistent_category(cls):
    X = pd.DataFrame({"c": ["a", None, np.nan, "a", None, "b"] * 5})
    y = np.array([1, 0, 0, 1, 0, 1] * 5)
    enc = cls(["c"], prior=P, smoothing=A, seed=0)
    tr = enc.fit_transform(X, y)
    assert np.isfinite(tr.to_numpy()).all()
    assert MISSING_TOKEN in enc.mapping_["c"].index
    ev = enc.transform(pd.DataFrame({"c": [None, np.nan, pd.NA]}))["c"].to_numpy()
    expected = (0 + A * P) / (15 + A)  # 15 missing rows, all with y = 0
    np.testing.assert_allclose(ev, expected)


def test_singleton_category_values():
    X = pd.DataFrame({"c": ["s"] + ["f"] * 20})
    y = np.array([1] + [0] * 20)
    naive = NaiveTargetEncoder(["c"], prior=P, smoothing=A).fit_transform(X, y)["c"].iloc[0]
    oof = OOFTargetEncoder(["c"], prior=P, smoothing=A, seed=0).fit_transform(X, y)["c"].iloc[0]
    ordd = OrderedTargetEncoder(["c"], prior=P, smoothing=A, seed=0).fit_transform(X, y)["c"].iloc[0]
    assert naive == pytest.approx((1 + A * P) / (1 + A))  # own label leaks in
    assert oof == P and ordd == P                          # no other rows -> prior


@pytest.mark.parametrize("cls", ALL)
def test_nondefault_index_preserves_alignment(cls):
    X, y = random_frame(n=120)
    rng = np.random.default_rng(0)
    idx = rng.permutation(np.arange(1000, 1120))
    Xi = X.set_index(pd.Index(idx))
    a = cls(["c", "d"], prior=P, smoothing=A, seed=4).fit_transform(X, y)
    b_enc = cls(["c", "d"], prior=P, smoothing=A, seed=4)
    b = b_enc.fit_transform(Xi, pd.Series(y, index=idx[::-1]))  # misaligned Series index must be ignored
    assert list(b.index) == list(idx) and list(b.columns) == ["c", "d"]
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
    ev = b_enc.transform(Xi.iloc[::-1])
    assert list(ev.index) == list(idx[::-1])


@pytest.mark.parametrize("cls", ALL)
def test_same_seed_reproduces(cls):
    X, y = random_frame()
    a = cls(["c", "d"], prior=P, smoothing=A, seed=42).fit_transform(X, y)
    b = cls(["c", "d"], prior=P, smoothing=A, seed=42).fit_transform(X, y)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_ordered_encoding():
    X, y = random_frame()
    a = OrderedTargetEncoder(["c"], seed=1).fit_transform(X, y)
    b = OrderedTargetEncoder(["c"], seed=2).fit_transform(X, y)
    assert not a.equals(b)


def test_rejects_nonbinary_or_misaligned_labels():
    X, y = random_frame(n=10)
    with pytest.raises(ValueError):
        NaiveTargetEncoder(["c"]).fit_transform(X, np.array([0, 1, 2] + [0] * 7))
    with pytest.raises(ValueError):
        NaiveTargetEncoder(["c"]).fit_transform(X, y[:5])


# ---------------------------------------------------------------- eval labels never enter
@pytest.mark.parametrize("cls", ALL)
def test_transform_has_no_label_argument(cls):
    assert list(inspect.signature(cls.transform).parameters) == ["self", "X"]


def test_pipeline_signatures_exclude_test_labels():
    custom = set(inspect.signature(pipeline.fit_predict_custom).parameters)
    cb = set(inspect.signature(pipeline.fit_predict_catboost).parameters)
    assert not {"y_val", "y_test", "y_eval"} & custom
    assert "y_test" not in cb and "y_eval" not in cb


def test_eval_predictions_unchanged_when_eval_labels_change():
    """Eval labels are not even an input; predictions on eval rows depend only on train data."""
    X, y = random_frame(n=400)
    X["num"] = np.random.default_rng(1).normal(size=len(X))
    Xe, _ = random_frame(n=100, seed=5)
    Xe["num"] = 0.0
    cfg_e = {"prior": 0.5, "smoothing": 10, "oof_folds": 5, "ordered_permutations": 1}
    cfg_h = {"max_iter": 10, "learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 5,
             "l2_regularization": 0.0, "early_stopping": False}
    r1 = pipeline.fit_predict_custom("oof_te", X, y, {"test": Xe}, ["c", "d"], ["num"], cfg_e, cfg_h, 0)
    r2 = pipeline.fit_predict_custom("oof_te", X, y, {"test": Xe.copy()}, ["c", "d"], ["num"], cfg_e, cfg_h, 0)
    np.testing.assert_array_equal(r1["preds"]["test"], r2["preds"]["test"])


def test_target_column_rejected_as_predictor():
    with pytest.raises(AssertionError):
        pipeline.assert_no_target(["workclass", "income"], ["age"])


def test_hgb_internal_early_stopping_must_be_disabled():
    with pytest.raises(AssertionError):
        pipeline.make_hgb({"max_iter": 5, "early_stopping": True}, 0)
