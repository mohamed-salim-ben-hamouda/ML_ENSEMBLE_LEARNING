from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import SEED


def bagging_models():
    trees = {"model__n_estimators": [100, 200]}
    return {
        "bagging": (BaggingClassifier(random_state=SEED), {"model__n_estimators": [20, 50]}),
        "random_forest": (RandomForestClassifier(random_state=SEED), trees),
        "extra_trees": (ExtraTreesClassifier(random_state=SEED), trees),
        "random_subspace": (BaggingClassifier(bootstrap=False, max_features=0.5,
                                              random_state=SEED),
                            {"model__n_estimators": [20, 50]}),
    }


def boosting_models():
    rate = {"model__learning_rate": [0.05, 0.1]}
    return {
        "gradient_boosting": (GradientBoostingClassifier(random_state=SEED), rate),
        "adaboost": (AdaBoostClassifier(random_state=SEED), {"model__n_estimators": [50, 100]}),
        "catboost": (CatBoostClassifier(iterations=200, random_seed=SEED, verbose=0,
                                        allow_writing_files=False), rate),
        "xgboost": (XGBClassifier(random_state=SEED), rate),
        "lightgbm": (LGBMClassifier(random_state=SEED, verbose=-1), rate),
    }


def stacking_models():
    lr = ("lr", LogisticRegression(max_iter=2000))
    tree = ("tree", DecisionTreeClassifier(max_depth=5, random_state=SEED))
    nb = ("nb", GaussianNB())
    forest = ("rf", RandomForestClassifier(n_estimators=50, random_state=SEED))

    def stack(base, final=None):
        return StackingClassifier(base, final or LogisticRegression(max_iter=2000), cv=3)

    return {
        "stacking": (stack([lr, tree, nb]), {}),
        "two_level_stacking": (stack([lr, tree, nb], stack([lr, forest])), {}),
        "multi_level_stacking": (stack([lr, tree, nb], stack([lr, tree], stack([lr, nb]))), {}),
    }


def reference_models():
    """Simple models, not ensembles: are the ensembles really worth it?"""
    return {
        "logistic_regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 1, 10]}),
        "decision_tree": (DecisionTreeClassifier(random_state=SEED),
                          {"model__max_depth": [3, 5, 10]}),
    }


FAMILIES = {"bagging": bagging_models, "boosting": boosting_models, "stacking": stacking_models,
            "reference": reference_models}
