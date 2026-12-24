import logging

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict)
from sklearn.utils.class_weight import compute_sample_weight

from config import SEED
from data_cleaning import clean
from models import FAMILIES
from preprocessing import build_pipeline
from tracking import log_run, promote

logger = logging.getLogger(__name__)


def load_data(name):
    X = clean(name)
    y = X.pop("target")
    groups = X.pop("lesion_id") if "lesion_id" in X else None
    return X, y, groups


def splits(X, y, groups):
    splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
    return splitter(5, shuffle=True, random_state=SEED).split(X, y, groups)


def fit(model, grid, X, y, groups, balance):
    weighted = balance and groups is not None
    pipe = build_pipeline(model, y, balance and not weighted)
    params = {"model__sample_weight": compute_sample_weight("balanced", y)} if weighted else {}
    if grid and groups is None:  # skin1 is not tuned
        pipe = GridSearchCV(pipe, grid, scoring="f1_macro", cv=3)
    return pipe.fit(X, y, **params)


def scores(y, proba):
    pred, kw = proba.argmax(axis=1), {"average": "macro", "zero_division": 0}
    result = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, **kw),
              "recall": recall_score(y, pred, **kw), "f1": f1_score(y, pred, **kw)}
    if proba.shape[1] > 2:
        return result | {"roc_auc": roc_auc_score(y, proba, multi_class="ovr")}
    sick = proba[:, 1]  # DS2: sick class only, with the normal and a lower threshold
    result |= {"roc_auc": roc_auc_score(y, sick), "auprc": average_precision_score(y, sick)}
    for t in (0.5, 0.3):
        result[f"sick_recall_{t}"] = recall_score(y, sick >= t)
        result[f"sick_precision_{t}"] = precision_score(y, sick >= t, zero_division=0)
    return result


def evaluate(model, grid, X, y, groups, balance):
    folds, matrix = [], 0
    for train, test in splits(X, y, groups):
        g = None if groups is None else groups.iloc[train]
        fitted = fit(model, grid, X.iloc[train], y.iloc[train], g, balance)
        proba = fitted.predict_proba(X.iloc[test])
        folds.append(scores(y.iloc[test], proba))
        matrix += confusion_matrix(y.iloc[test], proba.argmax(axis=1), labels=np.unique(y))
    return pd.DataFrame(folds).mean().to_dict(), matrix.tolist()


def screening(model, X_train, y_train, X_test, y_test, target=0.9):
    """DS2: threshold that finds 90% of the sick, chosen on the 80%, then checked on the 20%."""
    risk = cross_val_predict(model, X_train, y_train, method="predict_proba",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    threshold = min(0.5, np.quantile(risk[y_train == 1], 1 - target, method="lower"))
    result, risk = {"threshold": threshold, "sick": y_test.sum()}, model.predict_proba(X_test)[:, 1]
    for label, t in (("0.5", 0.5), ("tuned", threshold)):
        result[f"missed_{label}"] = ((risk < t) & (y_test == 1)).sum()
        result[f"false_alarms_{label}"] = ((risk >= t) & (y_test == 0)).sum()
    return result


def run_dataset(name, families=FAMILIES):
    X, y, groups = load_data(name)
    train, test = next(splits(X, y, groups))
    X_train, y_train = X.iloc[train], y.iloc[train]
    g_train = None if groups is None else groups.iloc[train]
    imbalanced = y.value_counts().max() / y.value_counts().min() >= 2
    results, best = [], None
    for balance in ([True, False] if imbalanced else [True]):  # DS2
        for family, get_models in families.items():
            for method, (model, grid) in get_models().items():
                cv, matrix = evaluate(model, grid, X_train, y_train, g_train, balance)
                row = {"dataset": name, "family": family, "method": method, "balanced": balance}
                logger.info("%s %s balanced=%s f1=%.3f", name, method, balance, cv["f1"])
                log_run(row, cv, matrix)
                results.append({**row, **cv, "confusion_matrix": matrix})
                if balance and family != "reference" and (best is None or cv["f1"] > best[0]):
                    best = (cv["f1"], model, grid, results[-1])
    challenger = fit(best[1], best[2], X_train, y_train, g_train, True)
    final = promote(name, challenger, X.iloc[test], y.iloc[test], scores)
    best[3].update(test_accuracy=final["accuracy"], test_f1=final["f1"])  # 20% never seen
    if y.nunique() == 2:
        best[3].update(screening(challenger, X_train, y_train, X.iloc[test], y.iloc[test]))
    return results
