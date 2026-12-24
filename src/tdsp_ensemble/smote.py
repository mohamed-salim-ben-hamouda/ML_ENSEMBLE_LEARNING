"""SMOTE test: does balancing the classes in the training folds help? (idea: ML_ENSEMBLE_LEARNING, our team)

Datasets with at least 2 patients of one class for 1 of the other. Same tuned models as the main results, 5-fold
CV on the training set, with and without SMOTE. Synthetic patients are created inside the training folds only.
Binary and ordinal features use SMOTE-NC, which copies an existing category instead of inventing "sex = 0.4".
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

from .config import RESULTS_DIR, RUNS_DIR
from .datasets import SPECS, load_prepared
from .imputers import make_imputer
from .protocol import N_FOLDS, SCORING, SEED, get_models, make_pipeline, split_data

MIN_RATIO = 2.0


def smote_pipeline(estimator, X: pd.DataFrame):
    cat = [bool(X[c].dropna().nunique() <= 10 and (X[c].dropna() % 1 == 0).all()) for c in X.columns]
    sampler = SMOTENC(np.flatnonzero(cat).tolist(), random_state=SEED) if any(cat) and not all(cat) else SMOTE(random_state=SEED)
    return ImbPipeline([("imputer", make_imputer("median")), ("scaler", StandardScaler()), ("smote", sampler),
                        ("clf", estimator)])


def run_smote() -> pd.DataFrame:
    rows = []
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for s in SPECS:
        X, y, _ = load_prepared(s)
        p = y.mean()
        if max(p, 1 - p) / min(p, 1 - p) < MIN_RATIO:
            continue
        X_tr, _, y_tr, _ = split_data(X, y)
        run = pd.read_csv(RUNS_DIR / f"{s.dataset_id}__median.csv").set_index("model")
        for name, (_, est, _) in get_models().items():
            params = json.loads(run.at[name, "best_params"])
            for smote, pipe in ((False, make_pipeline(est)), (True, smote_pipeline(est, X_tr))):
                pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
                r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=-1)
                rows.append({"dataset_id": s.dataset_id, "minority_is_disease": bool(p < 0.5), "model": name, "smote": smote,
                             **{m: r[f"test_{m}"].mean() for m in SCORING}})
        print(f"  smote {s.dataset_id} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "smote_comparison.csv", index=False)
    return df
