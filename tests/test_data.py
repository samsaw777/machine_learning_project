import numpy as np
import pandas as pd
import pytest

from te.data import COLUMNS, MISSING_LEVEL, parse_adult_file, check_overlap
from te.pipeline import compute_metrics

ROW = "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, {label}"
ROW_Q = "50, ?, 83311, Bachelors, 13, Married-civ-spouse, ?, Husband, White, Male, 0, 0, 13, ?, {label}"


def test_parse_test_file_header_periods_missing(tmp_path):
    f = tmp_path / "adult.test"
    f.write_text("|1x3 Cross validator\n" + ROW.format(label="<=50K.") + "\n"
                 + ROW_Q.format(label=">50K.") + "\n\n")
    df, info = parse_adult_file(f, is_test=True)
    assert list(df.columns) == COLUMNS and len(df) == 2
    assert df["income"].tolist() == [0, 1]
    assert df.loc[1, "workclass"] == MISSING_LEVEL and df.loc[1, "native-country"] == MISSING_LEVEL
    assert df.loc[0, "workclass"] == "State-gov"  # whitespace stripped
    assert df["age"].dtype == float
    assert info["missing_before_fill"] == {"workclass": 1, "occupation": 1, "native-country": 1}


def test_parse_rejects_bad_label(tmp_path):
    f = tmp_path / "adult.data"
    f.write_text(ROW.format(label="maybe") + "\n")
    with pytest.raises(AssertionError):
        parse_adult_file(f, is_test=False)


def test_overlap_detection(tmp_path):
    a = tmp_path / "adult.data"; a.write_text(ROW.format(label="<=50K") + "\n" + ROW_Q.format(label=">50K") + "\n")
    b = tmp_path / "adult.test"; b.write_text("|hdr\n" + ROW.format(label=">50K.") + "\n")
    tr, _ = parse_adult_file(a, False)
    te, _ = parse_adult_file(b, True)
    ov = check_overlap(tr, te)
    assert ov["test_rows_with_exact_feature_match_in_train"] == 1
    assert ov["of_which_label_also_seen_for_that_row_in_train"] == 0


def test_subgroup_auc_na_when_single_class():
    m = compute_metrics(np.array([1, 1, 1]), np.array([0.2, 0.6, 0.9]))
    assert np.isnan(m["roc_auc"]) and m["na_reason"] == "only one class present"
    assert m["n"] == 3
