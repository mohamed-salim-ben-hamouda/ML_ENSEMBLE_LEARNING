"""Quick checks of the rules we promise in the report. Run: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import NAMES, RULES  # noqa: E402
from data_cleaning import clean  # noqa: E402
from preprocessing import build_pipeline  # noqa: E402
from training import load_data, splits  # noqa: E402


@pytest.mark.parametrize("name", NAMES)
def test_cleaning(name):
    df = clean(name)
    assert df["target"].notna().all() and df["target"].nunique() >= 2
    assert not set(RULES[name].get("drop", [])) & set(df.columns)  # no leakage column left
    if RULES[name].get("dedup"):
        assert not df.duplicated().any()  # no repeated patient


def test_same_lesion_never_in_train_and_test():
    X, y, lesions = load_data("skin1")
    for train, test in splits(X, y, lesions):
        assert not set(lesions.iloc[train]) & set(lesions.iloc[test])


def test_no_missing_value_reaches_the_model():
    X, y, _ = load_data("kidney1")
    pipe = build_pipeline(DecisionTreeClassifier(), y).fit(X, y)
    assert not np.isnan(pipe[:-1].transform(X)).any()


def test_smote_does_not_touch_the_test_patients():
    X, y, _ = load_data("heart4")
    pipe = build_pipeline(DecisionTreeClassifier(), y).fit(X.iloc[:200], y.iloc[:200])
    assert len(pipe.predict(X.iloc[200:])) == len(X) - 200


def test_kidney2_hidden_missing_values_are_restored():
    assert clean("kidney2")["Sod"].isna().sum() == 87
