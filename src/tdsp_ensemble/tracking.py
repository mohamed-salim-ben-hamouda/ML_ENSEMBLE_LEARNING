"""MLflow: remembers every trained model (settings, scores) and keeps versions of the best one per dataset.

Server: ``MLFLOW_TRACKING_URI`` (the ``mlflow`` container in docker-compose). Without it, a local SQLite file
in ``outputs/mlflow`` is used. Tracking must never stop a training: if MLflow cannot be reached, the run goes on
and a warning is printed.

Registry: one registered model per dataset. A new model is the *challenger*; it becomes the *champion* only when
a person approves it (site or n8n). The comparison uses the cross-validated F1, never the test set.
"""
from __future__ import annotations

import json
import os
import urllib.request
import warnings

from .config import OUTPUTS

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "20")
EXPERIMENT = "disease-ensembles"


def uri() -> str:
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    d = OUTPUTS / "mlflow"
    d.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(d / 'mlflow.db').as_posix()}"


def available() -> bool:
    if os.environ.get("TDSP_NO_MLFLOW"):
        return False
    u = uri()
    if not u.startswith("http"):
        return True
    try:
        return urllib.request.urlopen(u.rstrip("/") + "/health", timeout=3).status == 200
    except OSError:
        return False


def _mlflow():
    import mlflow
    mlflow.set_tracking_uri(uri())
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        loc = None if uri().startswith("http") else (OUTPUTS / "mlflow" / "artifacts").as_uri()
        mlflow.create_experiment(EXPERIMENT, artifact_location=loc)
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def recommend(new_f1: float, champion_f1: float | None) -> dict:
    """Should the new model replace the current one? Strictly better cross-validated F1 only."""
    if champion_f1 is None:
        return {"promote": True, "reason": "No model has been approved for this dataset yet."}
    d = new_f1 - champion_f1
    if d > 1e-9:
        return {"promote": True, "reason": f"Its F1 is {d:.3f} higher than the approved model."}
    if d < -1e-9:
        return {"promote": False, "reason": f"Its F1 is {-d:.3f} lower than the approved model."}
    return {"promote": False, "reason": "Same F1 as the approved model: nothing to gain."}


def log_dataset_run(res, summary: dict, best_model, X_example) -> dict | None:
    """One parent run per dataset, one child per model; the best model is registered as the challenger."""
    if not available():
        warnings.warn("MLflow is not reachable: this run is saved in outputs/ only")
        return None
    try:
        mlflow = _mlflow()
        ds, imp = summary["dataset_id"], summary["imputation"]
        with mlflow.start_run(run_name=f"{ds} ({imp})") as parent:
            mlflow.set_tags({"dataset": ds, "imputation": imp, "level": "dataset"})
            mlflow.log_params({"rows": summary["n_rows"], "features": summary["n_features"],
                               "positive_rate": round(summary["positive_rate"], 4), "best_model": summary["best_model_cv_f1"]})
            mlflow.log_metrics({"best_cv_f1": summary["best_cv_f1"], "tuned_threshold": summary["threshold"]["tuned_threshold"]})
            for r in res.to_dict("records"):
                with mlflow.start_run(run_name=r["model"], nested=True):
                    mlflow.set_tags({"dataset": ds, "imputation": imp, "model": r["model"], "level": "model"})
                    mlflow.log_params(json.loads(r["best_params"]))
                    mlflow.log_metrics({k: float(v) for k, v in r.items()
                                        if k.startswith(("test_", "cv_")) or k == "fit_time_s"})
            if imp != "median":
                return {"run_id": parent.info.run_id}
            info = mlflow.sklearn.log_model(best_model, name="model", registered_model_name=ds,
                                            input_example=X_example.head(3), serialization_format="cloudpickle")
        client = mlflow.MlflowClient()
        v = info.registered_model_version
        client.set_registered_model_alias(ds, "challenger", v)
        client.set_model_version_tag(ds, v, "algorithm", summary["best_model_cv_f1"])
        client.set_model_version_tag(ds, v, "cv_f1", f"{summary['best_cv_f1']:.6f}")
        return {"run_id": parent.info.run_id, "version": int(v)}
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"MLflow logging failed ({type(e).__name__}: {e}); results are in outputs/")
        return None


def champion(dataset_id: str) -> dict | None:
    """The approved model of a dataset: version, algorithm, cross-validated F1 (None if nothing is approved)."""
    if not available():
        return None
    try:
        v = _mlflow().MlflowClient().get_model_version_by_alias(dataset_id, "champion")
        return {"version": int(v.version), "algorithm": v.tags.get("algorithm"), "cv_f1": float(v.tags["cv_f1"])}
    except Exception:  # noqa: BLE001  (unknown model or alias)
        return None


def decide(dataset_id: str, version: int, approved: bool) -> None:
    """Record the human decision: approve -> champion; reject -> the version is tagged as rejected."""
    client = _mlflow().MlflowClient()
    if approved:
        client.set_registered_model_alias(dataset_id, "champion", str(version))
    client.set_model_version_tag(dataset_id, str(version), "human_decision", "approved" if approved else "rejected")
