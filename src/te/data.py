"""Loading and preprocessing of the official UCI Adult train/test files.

Decisions (also recorded in the run manifest):
* Whitespace around every field is stripped.
* "?" is read as missing. Categorical missing values become the explicit level "Missing".
* The first line of adult.test ("|1x3 Cross validator") is skipped; blank trailing lines are ignored.
* Test labels have a trailing "." which is removed. ">50K" -> 1, "<=50K" -> 0.
* fnlwgt is kept as an ordinary numeric predictor. It is NOT used as a sample weight;
  every metric in this project is unweighted.
* Numeric imputation (median) is fitted later on the training partition only
  (see pipeline.NumericImputer); Adult's numeric columns happen to contain no missing values.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

UCI_BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/2/adult"
FILES = ["adult.data", "adult.test", "adult.names"]

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
TARGET = "income"
NUMERIC = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = [c for c in COLUMNS if c not in NUMERIC + [TARGET]]
MISSING_LEVEL = "Missing"
EXPECTED_ROWS = {"adult.data": 32561, "adult.test": 16281}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path) -> None:
    """Download the official files if they are not cached yet."""
    import urllib.request

    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = raw_dir / name
        if not dest.exists():
            urllib.request.urlretrieve(UCI_BASE + name, dest)


def parse_adult_file(path: Path, is_test: bool) -> tuple[pd.DataFrame, dict]:
    """Parse one Adult file into a clean frame with a 0/1 integer target."""
    df = pd.read_csv(
        path, header=None, names=COLUMNS, skiprows=1 if is_test else 0,
        dtype=str, skipinitialspace=True, skip_blank_lines=True, keep_default_na=False,
    )
    df = df.apply(lambda s: s.str.strip())
    df = df[df.ne("").any(axis=1)].reset_index(drop=True)  # drop any fully blank line
    assert list(df.columns) == COLUMNS, "unexpected columns"

    labels = df[TARGET].str.rstrip(".")
    bad = set(labels.unique()) - {">50K", "<=50K"}
    assert not bad, f"invalid labels: {bad}"
    df[TARGET] = (labels == ">50K").astype(int)

    df = df.replace("?", np.nan)
    missing_counts = {c: int(df[c].isna().sum()) for c in COLUMNS if df[c].isna().any()}
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
    for c in CATEGORICAL:
        df[c] = df[c].fillna(MISSING_LEVEL).astype(object)

    info = {"rows": len(df), "positive_rate": float(df[TARGET].mean()),
            "missing_before_fill": missing_counts}
    return df, info


def check_overlap(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Exact feature-row overlap (all predictors, excluding the label) between the files."""
    feats = [c for c in COLUMNS if c != TARGET]
    key = lambda d: pd.util.hash_pandas_object(d[feats].astype(str), index=False)
    tr_key, te_key = key(train), key(test)
    in_train = te_key.isin(set(tr_key))
    train_label_by_key = (
        pd.DataFrame({"k": tr_key.to_numpy(), "y": train[TARGET].to_numpy()})
        .groupby("k")["y"].agg(lambda s: set(s))
    )
    overl = pd.DataFrame({"k": te_key[in_train].to_numpy(), "y": test.loc[in_train, TARGET].to_numpy()})
    same_label = sum(y in train_label_by_key[k] for k, y in zip(overl.k, overl.y))
    return {
        "test_rows_with_exact_feature_match_in_train": int(in_train.sum()),
        "fraction_of_test": float(in_train.mean()),
        "of_which_label_also_seen_for_that_row_in_train": int(same_label),
        "duplicate_feature_rows_within_train": int(tr_key.duplicated().sum()),
        "duplicate_feature_rows_within_test": int(te_key.duplicated().sum()),
        "action": "none; official split preserved, overlap documented as a limitation",
    }


def load_adult(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw_dir = Path(raw_dir)
    download(raw_dir)
    train, tr_info = parse_adult_file(raw_dir / "adult.data", is_test=False)
    test, te_info = parse_adult_file(raw_dir / "adult.test", is_test=True)
    assert len(train) == EXPECTED_ROWS["adult.data"], len(train)
    assert len(test) == EXPECTED_ROWS["adult.test"], len(test)
    info = {
        "source_page": UCI_PAGE,
        "source_urls": {f: UCI_BASE + f for f in FILES},
        "sha256": {f: sha256(raw_dir / f) for f in FILES},
        "train_file": tr_info,
        "test_file": te_info,
        "overlap": check_overlap(train, test),
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "preprocessing": [
            "strip whitespace in all fields",
            "skip first line of adult.test (comment/header)",
            "remove trailing '.' from test labels; >50K->1, <=50K->0",
            "'?' -> missing; categorical missing -> explicit level 'Missing'",
            "numeric median imputation fitted on training partition only (no numeric NaNs present)",
            "fnlwgt used as an ordinary predictor; metrics are unweighted",
        ],
    }
    return train, test, info


# ---------------------------------------------------------------- Amazon (item 6)
# Kaggle "Amazon.com - Employee Access Challenge" labelled training file, obtained via
# catboost.datasets.amazon() (official CatBoost downloader, md5-checked tarball) and saved
# unchanged as data/raw/amazon/amazon_train.csv. The Kaggle test file is unlabelled and unused.
AMAZON_FILE = "amazon/amazon_train.csv"
AMAZON_SHA256 = "c50b119438fb8c8e84b2ddb9c0a28c76cb01afa3dc78b920cfea36eb506843a7"
AMAZON_TARGET = "ACTION"
AMAZON_CATEGORICAL = ["RESOURCE", "MGR_ID", "ROLE_ROLLUP_1", "ROLE_ROLLUP_2", "ROLE_DEPTNAME",
                      "ROLE_TITLE", "ROLE_FAMILY_DESC", "ROLE_FAMILY", "ROLE_CODE"]


def load_amazon(raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """All 9 columns are integer IDs and are treated as categorical (cast to str). No missing values."""
    path = Path(raw_dir) / AMAZON_FILE
    digest = sha256(path)
    assert digest == AMAZON_SHA256, f"amazon_train.csv checksum mismatch: {digest}"
    df = pd.read_csv(path)
    assert list(df.columns) == [AMAZON_TARGET] + AMAZON_CATEGORICAL
    assert len(df) == 32769 and set(df[AMAZON_TARGET].unique()) == {0, 1}
    assert not df.isna().any().any()
    df[AMAZON_CATEGORICAL] = df[AMAZON_CATEGORICAL].astype(str)
    info = {"sha256": {AMAZON_FILE: digest}, "rows": len(df),
            "pos_rate": float(df[AMAZON_TARGET].mean()),
            "n_levels": {c: int(df[c].nunique()) for c in AMAZON_CATEGORICAL}}
    return df, info
