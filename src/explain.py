"""XAI: explain the champion model of a dataset with SHAP."""
import matplotlib
import mlflow
import numpy as np
import pandas as pd
import shap

from config import REPORTS_DIR, SEED
from training import load_data, splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save(plot, path):
    plot()
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")


def explain(name):
    """Class 1 is explained: sick (skin1: melanoma, skin2: seborrheic dermatitis)."""
    pipe = mlflow.sklearn.load_model(f"models:/model-{name}@champion")
    pipe = getattr(pipe, "best_estimator_", pipe)
    X, y, groups = load_data(name)
    train, test = next(splits(X, y, groups))
    prepare = lambda part: pipe[:3].transform(X.iloc[part])  # encode, scale, impute
    background = shap.sample(prepare(train), 50, random_state=SEED)
    features = list(pipe[0].get_feature_names_out())
    explainer = shap.Explainer(lambda Z: pipe[-1].predict_proba(Z)[:, 1], background,
                               feature_names=features, seed=SEED)
    values = explainer(prepare(test[:100]), silent=True)
    folder = REPORTS_DIR / "XAI"
    folder.mkdir(parents=True, exist_ok=True)
    save(lambda: shap.plots.beeswarm(values, show=False), folder / f"{name}_global.png")
    patient = int(np.argmax(values.values.sum(axis=1)))  # patient with the highest risk
    values.data = X[features].iloc[test[:100]].to_numpy()  # show the real values, not scaled
    save(lambda: shap.plots.waterfall(values[patient], show=False), folder / f"{name}_patient.png")
    top = pd.Series(np.abs(values.values).mean(axis=0), features).sort_values(ascending=False)
    top.rename("mean_abs_shap").to_csv(folder / f"{name}_importance.csv", index_label="feature")
