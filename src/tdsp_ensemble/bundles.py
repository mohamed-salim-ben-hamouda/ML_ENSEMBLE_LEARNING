"""Fitted models kept on disk, one bundle per dataset (``outputs/models/<dataset_id>.joblib``).

A bundle holds the 8 tuned pipelines of the median run with their training and test data, so the site can
show how each model decides without training again. It is generated, never committed.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from .config import MODELS_DIR, RUNS_DIR


def path(dataset_id: str):
    return MODELS_DIR / f"{dataset_id}.joblib"


def _pack(pipe):
    """XGBoost's own pickle cannot move from Linux (Docker) to Windows: its model is stored in the portable UBJSON format."""
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "get_booster"):
        return pipe
    return {"steps": pipe.steps[:-1], "clf": clone(clf), "ubj": bytes(clf.get_booster().save_raw("ubj"))}


def _unpack(m):
    if not isinstance(m, dict):
        return m
    m["clf"].load_model(bytearray(m["ubj"]))
    return Pipeline([*m["steps"], ("clf", m["clf"])])


def save(dataset_id, models, X_tr, X_te, y_tr, y_te, best, threshold, cv_f1) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"dataset_id": dataset_id, "models": {k: _pack(m) for k, m in models.items()}, "X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te,
                 "best": best, "threshold": float(threshold), "cv_f1": {k: float(v) for k, v in cv_f1.items()}},
                path(dataset_id), compress=3)


@lru_cache(maxsize=4)
def _load(file: str, mtime: float) -> dict:
    b = joblib.load(file)
    b["models"] = {k: _unpack(m) for k, m in b["models"].items()}
    return b


def load(dataset_id: str) -> dict:
    p = path(dataset_id)
    if not p.exists():
        raise FileNotFoundError(f"no saved model for {dataset_id}: train it first (site, workflow 2 or `save-models`)")
    return _load(str(p), p.stat().st_mtime)


def rebuild(dataset_id: str) -> float:
    """Refit the 8 models from the best parameters of an existing run (no grid search) and save the bundle.

    Returns the largest difference with the test metrics of the run: 0 means the same models."""
    from .datasets import get_spec, load_prepared
    from .protocol import METRICS, compute_metrics, get_models, make_pipeline, split_data
    X, y, _ = load_prepared(get_spec(dataset_id))
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    run = pd.read_csv(RUNS_DIR / f"{dataset_id}__median.csv").set_index("model")
    summary = json.loads((RUNS_DIR / f"{dataset_id}__median__summary.json").read_text())
    models, gap = {}, 0.0
    for name, (_, est, _) in get_models().items():
        m = make_pipeline(est).set_params(**{f"clf__{k}": v for k, v in json.loads(run.at[name, "best_params"]).items()})
        models[name] = m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        t = compute_metrics(y_te, (p >= 0.5).astype(int), p)
        gap = max(gap, max(abs(t[k] - run.at[name, f"test_{k}"]) for k in METRICS))
    save(dataset_id, models, X_tr, X_te, y_tr, y_te, best=summary["best_model_cv_f1"],
         threshold=summary["threshold"]["tuned_threshold"], cv_f1=run["cv_f1_mean"].to_dict())
    return gap
