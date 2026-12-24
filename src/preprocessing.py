import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler

from config import SEED


class ConsensusImputer(TransformerMixin, BaseEstimator):
    """Try 3 techniques, then average only the values that agree with the majority."""

    def fit(self, X, y=None):
        techniques = [SimpleImputer(strategy="median"), KNNImputer(n_neighbors=5),
                      IterativeImputer(random_state=SEED)]
        self.imputers_ = [technique.fit(X) for technique in techniques]
        return self

    def transform(self, X):
        values = np.stack([imputer.transform(X) for imputer in self.imputers_])
        agree = np.abs(values - np.median(values, axis=0)) <= 0.5  # 0.5 scaled unit
        return (values * agree).sum(axis=0) / agree.sum(axis=0)


def preprocessing(y, balance=True):
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encode = ColumnTransformer(
        [("text", encoder, make_column_selector(dtype_exclude="number"))],
        remainder="passthrough", verbose_feature_names_out=False)
    steps = [("encode", encode), ("scale", RobustScaler()), ("impute", ConsensusImputer())]
    counts = y.value_counts()
    if balance and counts.max() / counts.min() >= 2:
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=SEED)))
    return steps


def build_pipeline(model, y, balance=True):
    return Pipeline(preprocessing(y, balance) + [("model", model)])
