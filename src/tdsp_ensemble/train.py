"""TDSP stage 3 - Modeling: train, tune and evaluate the 8 models on one dataset.

``run_dataset("kidney_D13", "ann")`` reproduces the group's ``run_experiment`` (same split, grid search,
test metrics and 5-fold CV) with the chosen imputation, then adds:
  * the confusion counts on the test set (RQ2);
  * for the model with the best CV F1, a decision threshold tuned out-of-fold on the training set to
    reach 90 % recall, applied once to the test set (RQ2);
  * for the ANN runs, a direct measure of imputation quality, median vs ANN (RQ4).
Outputs: ``outputs/runs/<dataset_id>__<imputation>.csv`` (one row per model) and ``...__summary.json``.
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate

from . import bundles, tracking
from .config import MEMBER, RUNS_DIR
from .datasets import get_spec, load_prepared
from .imputers import imputation_error
from .protocol import (_MEMORY, METRICS, N_FOLDS, PROTOCOL_VERSION, SCORING, SEED, TUNING_METRIC,
                       compute_metrics, get_models, make_pipeline, split_data)

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")   # parallel workers

TARGET_RECALL = 0.90


def run_path(dataset_id: str, imputation: str):
    return RUNS_DIR / f"{dataset_id}__{imputation}.csv"


def summary_path(dataset_id: str, imputation: str):
    return RUNS_DIR / f"{dataset_id}__{imputation}__summary.json"


def tuned_threshold(model, X_tr, y_tr, cv) -> float:
    """Highest threshold whose out-of-fold recall on the training set reaches TARGET_RECALL (never > 0.5)."""
    oof = cross_val_predict(clone(model), X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    _, rec, thr = precision_recall_curve(y_tr, oof)
    ok = np.where(rec[:-1] >= TARGET_RECALL)[0]
    return min(float(thr[ok].max()), 0.5) if len(ok) else 0.5


def train_model(est, grid, X_tr, X_te, y_tr, y_te, cv, imputation="median"):
    """Group protocol for one model: grid search on the training set, test metrics, 5-fold CV of the tuned model.

    Returns (fitted pipeline, best parameters, test metrics, CV scores per fold)."""
    gs = GridSearchCV(make_pipeline(est, imputation), {f"clf__{k}": v for k, v in grid.items()},
                      scoring=TUNING_METRIC, cv=cv, n_jobs=-1)
    gs.fit(X_tr, y_tr)
    best = gs.best_estimator_
    proba = best.predict_proba(X_te)[:, 1]
    test = compute_metrics(y_te, (proba >= 0.5).astype(int), proba)
    cvres = cross_validate(clone(best), X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=-1)
    params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    return best, params, test, {m: cvres[f"test_{m}"] for m in METRICS}


def run_dataset(key: str, imputation: str = "median", verbose: bool = True) -> dict:
    spec = get_spec(key)
    X, y, prep_log = load_prepared(spec)
    has_missing = bool(X.isna().any().any())
    if imputation == "ann" and not has_missing:
        raise ValueError(f"{spec.dataset_id} has no missing value: ANN imputation is not applicable")

    t_start = time.time()
    # the imputer cache only helps inside one run (same folds for every model): start each run clean
    _MEMORY.clear(warn=False)
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    meta = {"member": MEMBER, "disease": spec.disease, "dataset_id": spec.dataset_id,
            "dataset_name": spec.name, "source": spec.source, "paper_id": spec.article_id}
    rows, fitted = [], {}
    if verbose:
        print(f"### {spec.dataset_id} ({spec.name}) | imputation = {imputation} | X {X.shape}, "
              f"positives {y.mean():.1%}", flush=True)
    for name, (family, est, grid) in get_models().items():
        t0 = time.time()
        best, params, test, folds = train_model(est, grid, X_tr, X_te, y_tr, y_te, cv, imputation)
        row = {"protocol_version": PROTOCOL_VERSION, **meta,
               "n_rows": len(X), "n_features": X.shape[1], "positive_rate": round(float(np.mean(y)), 4),
               "model": name, "family": family,
               "best_params": json.dumps(params, default=str),
               "fit_time_s": round(time.time() - t0, 1)}
        row.update({f"test_{m}": test[m] for m in METRICS})
        row.update({f"cv_{m}_mean": folds[m].mean() for m in METRICS})
        row.update({f"cv_{m}_std": folds[m].std() for m in METRICS})
        # additions to the group format (extra columns, ignored by the merge if not needed)
        row.update({"imputation": imputation, "missing_pct": round(float(X.isna().mean().mean() * 100), 2),
                    **{f"test_{k}": test[k] for k in ("tp", "fp", "fn", "tn")}})
        rows.append(row)
        fitted[name] = best
        if verbose:
            print(f"  {name:26s} test F1={test['f1']:.3f} AUC={test['roc_auc']:.3f}  "
                  f"CV F1={row['cv_f1_mean']:.3f}±{row['cv_f1_std']:.3f}  ({row['fit_time_s']}s)", flush=True)
    res = pd.DataFrame(rows)

    # RQ2: decision threshold for the model chosen on CV (never on the test set)
    best_name = res.loc[res.cv_f1_mean.idxmax(), "model"]
    thr = tuned_threshold(fitted[best_name], X_tr, y_tr, cv)
    proba = fitted[best_name].predict_proba(X_te)[:, 1]
    at_thr = compute_metrics(y_te, (proba >= thr).astype(int), proba)
    at_05 = res.set_index("model").loc[best_name]

    summary = {"dataset_id": spec.dataset_id, "code": spec.code, "imputation": imputation,
               "n_rows": int(len(X)), "n_features": int(X.shape[1]), "has_missing": has_missing,
               "positive_rate": float(y.mean()), "prep_log": prep_log,
               "best_model_cv_f1": best_name, "best_cv_f1": float(res.cv_f1_mean.max()),
               "best_model_test_f1": res.loc[res.test_f1.idxmax(), "model"], "best_test_f1": float(res.test_f1.max()),
               "threshold": {"model": best_name, "tuned_threshold": thr,
                             "default": {"recall": float(at_05.test_recall), "precision": float(at_05.test_precision),
                                         "f1": float(at_05.test_f1), "fn": int(at_05.test_fn), "fp": int(at_05.test_fp)},
                             "tuned": {k: (float(at_thr[k]) if k not in ("fn", "fp") else int(at_thr[k]))
                                       for k in ("recall", "precision", "f1", "fn", "fp")}}}
    # RQ4: direct imputation quality (median vs ANN) on hidden observed test cells
    if imputation == "ann":
        summary["imputation_quality"] = {k: imputation_error(k, X_tr, X_te) for k in ("median", "ann")}
    summary["duration_s"] = round(time.time() - t_start, 1)

    res.to_csv(run_path(spec.dataset_id, imputation), index=False)
    summary_path(spec.dataset_id, imputation).write_text(json.dumps(summary, indent=2, default=str))
    if imputation == "median":                       # the models used by the site and by MLflow
        bundles.save(spec.dataset_id, fitted, X_tr, X_te, y_tr, y_te, best=best_name, threshold=thr,
                     cv_f1=dict(zip(res.model, res.cv_f1_mean)))
    tracking.log_dataset_run(res, summary, fitted[best_name], X_tr)
    if verbose:
        print(f"  -> best CV F1: {best_name} ({summary['best_cv_f1']:.3f}); {summary['duration_s']} s", flush=True)
    return summary


def jobs(imputation: str = "both") -> list[dict]:
    """The list of (dataset, imputation) runs. ANN runs only where the prepared data has missing values."""
    from .datasets import SPECS
    out = []
    for s in SPECS:
        X, _, _ = load_prepared(s)
        has_missing = bool(X.isna().any().any())
        for imp in (("median", "ann") if imputation == "both" else (imputation,)):
            if imp == "ann" and not has_missing:
                continue
            out.append({"dataset_id": s.dataset_id, "imputation": imp, "n_rows": int(len(X))})
    return out
