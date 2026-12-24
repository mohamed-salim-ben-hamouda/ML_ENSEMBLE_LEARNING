"""Fast checks of the data preparation, the ANN imputer and the protocol (no model training).

    PYTHONPATH=src pytest -q
"""
import numpy as np
import pytest

from tdsp_ensemble.datasets import SPECS, get_spec, load_prepared
from tdsp_ensemble.imputers import ANNImputer
from tdsp_ensemble.protocol import get_models
from tdsp_ensemble.validate import leakage_audit

# rows after preparation (duplicates removed, one row per lesion for skin1)
EXPECTED_ROWS = {"heart_D1": 918, "heart_D2": 303, "heart_D3": 302, "heart_D4": 299, "liver_D5": 341,
                 "liver_D6": 570, "liver_D7": 450, "diabetes_D8": 251, "diabetes_D9": 768, "diabetes_D10": 319,
                 "diabetes_D11": 1146, "kidney_D12": 400, "kidney_D13": 400, "kidney_D14": 90, "skin_D15": 7470,
                 "skin_D16": 366}


def test_sixteen_datasets():
    assert len(SPECS) == 16
    assert {s.article_id for s in SPECS} == {f"D{i}" for i in range(1, 17)}


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.dataset_id)
def test_preparation(spec):
    X, y, _ = load_prepared(spec)
    assert len(X) == EXPECTED_ROWS[spec.dataset_id]
    assert X.select_dtypes(exclude="number").empty
    assert set(y.unique()) == {0, 1}
    assert y.value_counts().min() >= 10
    # no exact duplicate (features + label); skin1: distinct lesions can share age / sex / body site.
    # Same features with opposite labels can remain (label noise, e.g. 19 pairs in diabetes3).
    full = X.assign(_y=y.values)
    assert not full.duplicated().any() or spec.code == "skin1"


def test_known_leaks_removed():
    X, _, _ = load_prepared(get_spec("skin1"))
    assert not any(c.startswith("dxtype") for c in X.columns)
    X, _, _ = load_prepared(get_spec("heart4"))
    assert "time" not in X.columns
    X, _, _ = load_prepared(get_spec("liver3"))
    assert not any("Stage" in c or "Surveillance" in c for c in X.columns)


@pytest.mark.parametrize("code, renamed", [
    ("heart1", {"resting bp s": "trestbps", "cholesterol": "chol", "max heart rate": "thalach"}),
    ("heart3", {}),
])
def test_heart_labels_agree_with_uci_cleveland(code, renamed):
    # heart1 and heart3 contain the UCI Cleveland patients of heart2, whose label is documented
    # (num > 0 = disease): the same patient must have the same label in every version.
    keys = ["age", "sex", "trestbps", "chol", "thalach", "oldpeak"]
    X2, y2, _ = load_prepared(get_spec("heart2"))
    X, y, _ = load_prepared(get_spec(code))
    same = X2[keys].assign(uci=y2).merge(X.rename(columns=renamed)[keys].assign(label=y), on=keys)
    assert len(same) >= 300
    assert (same.uci == same.label).mean() == 1.0


def test_leakage_audit_catches_dx_type():
    from tdsp_ensemble.datasets import load_raw, prep_skin1
    X, y = prep_skin1(load_raw(get_spec("skin1")), [], with_dx_type=True)
    flagged = {f["feature"] for f in leakage_audit(X, y)}
    assert any(f.startswith("dxtype") for f in flagged)


def test_ann_imputer_fills_and_respects_types():
    rng = np.random.default_rng(0)
    n = 300
    a = rng.normal(100, 15, n)
    b = 2 * a + rng.normal(0, 5, n)                  # strongly related to a
    c = (a > 100).astype(float)                      # binary
    X = np.column_stack([a, b, c])
    Xm = X.copy()
    Xm[rng.random(n) < 0.2, 1] = np.nan
    Xm[rng.random(n) < 0.2, 2] = np.nan
    out = ANNImputer().fit(Xm).transform(Xm)
    assert not np.isnan(out).any()
    assert set(np.unique(out[:, 2])) <= {0.0, 1.0}    # binary stays binary
    miss = np.isnan(Xm[:, 1])
    ann_err = np.sqrt(np.mean((out[miss, 1] - X[miss, 1]) ** 2))
    med_err = np.sqrt(np.mean((np.nanmedian(Xm[:, 1]) - X[miss, 1]) ** 2))
    assert ann_err < 0.5 * med_err                   # uses the relation with a: far better than the median


def test_protocol_matches_group_common_block():
    models = get_models()
    assert list(models) == ["DecisionTree (ref)", "LogisticRegression (ref)", "Bagging", "RandomForest",
                            "GradientBoosting", "AdaBoost", "XGBoost", "Stacking"]
    assert models["XGBoost"][2] == {"n_estimators": [100, 300], "max_depth": [3, 5],
                                    "learning_rate": [0.05, 0.1], "subsample": [0.8, 1.0]}
