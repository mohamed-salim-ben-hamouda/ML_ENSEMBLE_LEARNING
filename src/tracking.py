import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from config import ROOT


def setup_tracking():
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("disease-ensembles")


def log_run(row, metrics, matrix):
    with mlflow.start_run(run_name=f"{row['dataset']}-{row['method']}"):
        mlflow.log_params(row)
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"confusion_matrix": matrix}, "confusion_matrix.json")


def promote(name, challenger, X_test, y_test, scores):
    """Replace the champion only if the challenger has a higher macro-F1."""
    model_name, client = f"model-{name}", MlflowClient()
    new = scores(y_test, challenger.predict_proba(X_test))
    try:
        client.get_model_version_by_alias(model_name, "champion")
        champion = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
        old = scores(y_test, champion.predict_proba(X_test))["f1"]
    except (MlflowException, OSError, ValueError):  # no champion yet, or one that no longer fits
        old = -1.0
    if new["f1"] > old:
        info = mlflow.sklearn.log_model(challenger, name="model",
                                        registered_model_name=model_name,
                                        serialization_format="cloudpickle")
        client.set_registered_model_alias(model_name, "champion", info.registered_model_version)
    return new
