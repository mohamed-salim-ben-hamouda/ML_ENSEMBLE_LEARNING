"""Is the consensus imputation better than one technique alone? Including a neural network (ANN)."""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPRegressor

from config import REPORTS_DIR, SEED
from preprocessing import ConsensusImputer, build_pipeline
from training import load_data, splits

DATASETS = ["heart1", "heart2", "heart3", "liver2", "diab2", "diab3", "kidney1", "kidney2"]


def techniques():
    ann = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, early_stopping=True,
                       random_state=SEED)
    return {"median": SimpleImputer(strategy="median"), "knn": KNNImputer(n_neighbors=5),
            "iterative": IterativeImputer(random_state=SEED),
            "ann": IterativeImputer(ann, max_iter=5, random_state=SEED),
            "consensus": ConsensusImputer()}


def hidden_error(imputer, train, test, hidden):
    """Hide known values, impute them, and measure the error (1 = one standard deviation)."""
    masked = np.where(hidden, np.nan, test)
    error = (imputer.fit(train).transform(masked) - test) / np.nanstd(train, axis=0)
    return np.sqrt(np.mean(error[hidden] ** 2))


def check(name):
    X, y, groups = load_data(name)
    train, test = next(splits(X, y, groups))
    X_train, y_train = X.iloc[train], y.iloc[train]
    forest = RandomForestClassifier(n_estimators=200, random_state=SEED)
    prepare = build_pipeline(forest, y_train, balance=False)[:2].fit(X_train)  # encode, scale
    A, B = np.asarray(prepare.transform(X_train)), np.asarray(prepare.transform(X.iloc[test]))
    hidden = ~np.isnan(B) & (np.random.default_rng(SEED).random(B.shape) < 0.15)
    rows = []
    for technique, imputer in techniques().items():
        pipe = build_pipeline(forest, y_train).set_params(impute=imputer)
        f1 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro").mean()
        rows.append({"dataset": name, "technique": technique, "f1": f1,
                     "error": hidden_error(imputer, A, B, hidden)})
    return rows


def main():
    warnings.filterwarnings("ignore")  # the ANN does not always converge
    table = pd.DataFrame([row for name in DATASETS for row in check(name)])
    table.round(3).to_csv(REPORTS_DIR / "imputation.csv", index=False)


if __name__ == "__main__":
    main()
