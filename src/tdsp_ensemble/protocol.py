"""TDSP stage 3 - Modeling: the group's common experimental protocol.

Same models, hyperparameter grids, split, cross-validation and metrics as the "BLOC COMMUN" cell of the
members' notebooks (protocol version 1.0), so the results of this pipeline can be merged with theirs.
The only addition is the ``imputation`` argument of ``make_pipeline``: "median" reproduces the group
protocol exactly, "ann" swaps the first pipeline step for the ANN imputer.
"""
from __future__ import annotations

from joblib import Memory
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import CACHE_DIR
from .imputers import make_imputer

PROTOCOL_VERSION = "1.0"
SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc", "auprc": "average_precision"}
TUNING_METRIC = "f1"
REFERENCE_MODELS = ["DecisionTree (ref)", "LogisticRegression (ref)"]


def get_models():
    """name -> (family, estimator, hyperparameter grid). Identical to the group's common block."""
    stacking = StackingClassifier(
        estimators=[("rf", RandomForestClassifier(n_estimators=200, random_state=SEED)),
                    ("knn", KNeighborsClassifier(n_neighbors=7)),
                    ("svc", SVC(probability=True, random_state=SEED)),
                    ("nb", GaussianNB()),
                    ("dt", DecisionTreeClassifier(max_depth=5, random_state=SEED))],
        final_estimator=LogisticRegression(max_iter=1000),
        stack_method="predict_proba", cv=5, n_jobs=-1)
    return {
        "DecisionTree (ref)": ("Référence", DecisionTreeClassifier(random_state=SEED),
                               {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 5]}),
        "LogisticRegression (ref)": ("Référence", LogisticRegression(max_iter=1000),
                                     {"C": [0.1, 1, 10]}),
        "Bagging": ("Bagging", BaggingClassifier(DecisionTreeClassifier(), random_state=SEED, n_jobs=-1),
                    {"n_estimators": [50, 100, 200], "max_samples": [0.7, 1.0]}),
        "RandomForest": ("Bagging", RandomForestClassifier(random_state=SEED, n_jobs=-1),
                         {"n_estimators": [100, 300], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 3]}),
        "GradientBoosting": ("Boosting", GradientBoostingClassifier(random_state=SEED),
                             {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]}),
        "AdaBoost": ("Boosting", AdaBoostClassifier(random_state=SEED),
                     {"n_estimators": [50, 100, 200], "learning_rate": [0.5, 1.0]}),
        "XGBoost": ("Boosting", XGBClassifier(random_state=SEED, eval_metric="logloss", n_jobs=-1),
                    {"n_estimators": [100, 300], "max_depth": [3, 5], "learning_rate": [0.05, 0.1],
                     "subsample": [0.8, 1.0]}),
        "Stacking": ("Stacking", stacking, {"final_estimator__C": [0.1, 1, 10]}),
    }


_MEMORY = Memory(location=str(CACHE_DIR), verbose=0)


def make_pipeline(estimator, imputation: str = "median", cache: bool = True):
    """imputation -> standardisation -> classifier.

    With ``cache``, fitted imputers are memoised on disk: the grid search fits the same imputer on the same
    training fold for every hyperparameter combination, and the ANN imputer is expensive.
    """
    return Pipeline([("imputer", make_imputer(imputation)),
                     ("scaler", StandardScaler()),
                     ("clf", estimator)],
                    memory=_MEMORY if (cache and imputation == "ann") else None)


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, y_proba),
            "auprc": average_precision_score(y_true, y_proba),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def split_data(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
