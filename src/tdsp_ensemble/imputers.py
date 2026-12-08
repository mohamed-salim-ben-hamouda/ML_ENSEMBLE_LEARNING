"""ANN-based imputation of missing values (TDSP stage 3 - Modeling, preprocessing step).

``ANNImputer`` predicts every missing value from the other features with a small multilayer perceptron
(MLP, 2 hidden layers). It uses the MICE scheme (scikit-learn ``IterativeImputer``): missing values are
first filled with the median, then each incomplete feature is re-predicted by an MLP trained on the
other features, in a loop, until the imputed values stabilise.

It is a scikit-learn transformer, so it lives *inside* the model pipeline: it is fitted on the training
fold only and then applied to the validation / test fold, exactly like the median imputer of the group
protocol. No information from the test data reaches the imputer.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class ANNImputer(BaseEstimator, TransformerMixin):
    """MICE imputation with an MLP regressor per incomplete feature.

    Parameters
    ----------
    hidden_layer_sizes : neurons of the MLP hidden layers
    max_iter : number of MICE rounds over the incomplete features
    alpha : L2 regularisation of the MLP (small datasets -> some regularisation)
    random_state : seed

    After imputation, values are clipped to the range observed in training, and features that are
    discrete in training (integers with at most 10 distinct values: binary, ordinal or one-hot codes)
    are rounded to the nearest observed value, so a binary feature stays 0/1.
    """

    def __init__(self, hidden_layer_sizes=(32, 16), max_iter=10, alpha=1e-3, random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state

    def _mlp(self):
        # Inputs AND the predicted feature are standardised: without target scaling the MLP cannot learn
        # features measured in thousands (e.g. white blood cell count) and imputes worse than the median.
        net = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=self.hidden_layer_sizes, activation="relu", alpha=self.alpha,
                         learning_rate_init=1e-3, max_iter=500, early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=20, random_state=self.random_state))
        return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())

    def fit(self, X, y=None):
        X = np.array(X, dtype=float, copy=True)   # copy: joblib may pass read-only memmaps
        self.n_features_in_ = X.shape[1]
        observed = [X[~np.isnan(X[:, j]), j] for j in range(X.shape[1])]
        self.min_ = np.array([o.min() if len(o) else -np.inf for o in observed])
        self.max_ = np.array([o.max() if len(o) else np.inf for o in observed])
        self.discrete_values_ = {}
        for j, o in enumerate(observed):
            u = np.unique(o)
            if len(u) and len(u) <= 10 and np.allclose(u, np.round(u)):
                self.discrete_values_[j] = u
        self.has_missing_ = bool(np.isnan(X).any())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if self.has_missing_:
                self.imputer_ = IterativeImputer(estimator=self._mlp(), max_iter=self.max_iter, tol=1e-3,
                                                 initial_strategy="median", skip_complete=True,
                                                 keep_empty_features=True, random_state=self.random_state)
                self.imputer_.fit(X)
            # fallback for a feature that is missing at transform time but was complete in training
            self.median_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)   # copy: joblib may pass read-only memmaps
        miss = np.isnan(X)
        if not miss.any():
            return X
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            out = self.imputer_.transform(X) if self.has_missing_ else X.copy()
        still = np.isnan(out)
        if still.any():
            out[still] = self.median_.transform(X)[still]
        out = np.clip(out, self.min_, self.max_)
        for j, vals in self.discrete_values_.items():
            m = miss[:, j]
            if m.any():
                idx = np.abs(out[m, j][:, None] - vals[None, :]).argmin(axis=1)
                out[m, j] = vals[idx]
        return out


def make_imputer(kind: str):
    if kind == "median":
        return SimpleImputer(strategy="median")
    if kind == "ann":
        return ANNImputer()
    raise ValueError(f"unknown imputation {kind!r} (median | ann)")


def imputation_error(kind: str, X_train, X_test, mask_rate=0.15, seed=42) -> dict:
    """Direct measure of imputation quality: hide a share of the *observed* test values, impute them
    with an imputer fitted on the training data, and compare with the truth.

    Returns the normalised RMSE (RMSE / training std, averaged over continuous features) and the
    accuracy on discrete features (binary / ordinal / one-hot), both computed on hidden cells only.
    """
    rng = np.random.default_rng(seed)
    Xtr, Xte = np.asarray(X_train, float), np.asarray(X_test, float)
    obs = ~np.isnan(Xte)
    hide = obs & (rng.random(Xte.shape) < mask_rate)
    if not hide.any():
        return {"nrmse": np.nan, "discrete_acc": np.nan, "n_hidden": 0}
    Xm = Xte.copy()
    Xm[hide] = np.nan
    # the imputer must also see missing values in training to learn how to fill every feature:
    # hide the same share of training cells (the classifier pipeline is not affected by this check)
    Xtr_m = Xtr.copy()
    Xtr_m[(~np.isnan(Xtr)) & (rng.random(Xtr.shape) < mask_rate)] = np.nan
    imp = make_imputer(kind).fit(Xtr_m)
    Xi = imp.transform(Xm)
    std = np.nanstd(Xtr, axis=0)
    nrmse, accs = [], []
    for j in range(Xte.shape[1]):
        h = hide[:, j]
        if not h.any():
            continue
        u = np.unique(Xtr[~np.isnan(Xtr[:, j]), j])
        discrete = len(u) <= 10 and np.allclose(u, np.round(u))
        if discrete:
            accs.append(np.mean(np.isclose(Xi[h, j], Xte[h, j])))
        elif std[j] > 0:
            nrmse.append(np.sqrt(np.mean((Xi[h, j] - Xte[h, j]) ** 2)) / std[j])
    return {"nrmse": float(np.mean(nrmse)) if nrmse else np.nan,
            "discrete_acc": float(np.mean(accs)) if accs else np.nan,
            "n_hidden": int(hide.sum())}
