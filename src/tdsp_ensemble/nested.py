"""Nested cross-validation (idea: ensemble_tdsp_project, our team).

The main protocol tunes and scores a model on the same 5 folds, which flatters it slightly. Here the outer 5 folds
only score: the grid search runs again inside each outer training part. Every patient is predicted exactly once by a
model that never saw them. Same models and grids as the group protocol, median imputation.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import NESTED_DIR, RESULTS_DIR
from .datasets import SPECS, get_spec, load_prepared
from .protocol import METRICS, N_FOLDS, SEED, TUNING_METRIC, compute_metrics, get_models, make_pipeline


def nested_scores(est, grid, X, y, outer) -> tuple[list[dict], np.ndarray]:
    oof, folds = np.full(len(y), np.nan), []
    for tr, te in outer.split(X, y):
        inner = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
        gs = GridSearchCV(make_pipeline(est), {f"clf__{k}": v for k, v in grid.items()}, scoring=TUNING_METRIC,
                          cv=inner, n_jobs=-1).fit(X.iloc[tr], y.iloc[tr])
        p = gs.predict_proba(X.iloc[te])[:, 1]
        oof[te] = p
        folds.append(compute_metrics(y.iloc[te], (p >= 0.5).astype(int), p))
    return folds, oof


def run_nested(keys: list[str] | None = None, skip_done: bool = True) -> pd.DataFrame:
    outer = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for spec in ([get_spec(k) for k in keys] if keys else SPECS):
        out = NESTED_DIR / f"{spec.dataset_id}.csv"
        if skip_done and out.exists():
            continue
        X, y, _ = load_prepared(spec)
        t0, rows = time.time(), []
        for name, (_, est, grid) in get_models().items():
            folds, oof = nested_scores(est, grid, X, y, outer)
            f = pd.DataFrame(folds)
            rows.append({"dataset_id": spec.dataset_id, "model": name,
                         **{f"nested_{m}_mean": f[m].mean() for m in METRICS}, **{f"nested_{m}_std": f[m].std(ddof=0) for m in METRICS},
                         "nested_oof_auc": roc_auc_score(y, oof), "nested_fn": int(f.fn.sum()), "nested_fp": int(f.fp.sum())})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"  nested {spec.dataset_id} done in {time.time() - t0:.0f} s", flush=True)
    df = pd.concat([pd.read_csv(p) for p in sorted(NESTED_DIR.glob("*.csv"))], ignore_index=True)
    df.to_csv(RESULTS_DIR / "nested_cv.csv", index=False)
    return df
