"""Command-line entry point: the same steps the n8n workflows trigger through the API.

    python -m tdsp_ensemble validate                      # workflow 1: data validation + leakage audit
    python -m tdsp_ensemble jobs                          # list the (dataset x imputation) runs
    python -m tdsp_ensemble train kidney_D13 --imputation ann
    python -m tdsp_ensemble run-all [--imputation both]   # workflow 2 without n8n
    python -m tdsp_ensemble analyze                       # workflow 3: statistics + report
    python -m tdsp_ensemble serve [--port 8000]           # REST API used by n8n, and the interactive site
    python -m tdsp_ensemble save-models                   # rebuild the saved models from existing runs (no grid search)
    python -m tdsp_ensemble log-models                    # send the existing runs and models to MLflow
    python -m tdsp_ensemble nested                        # nested cross-validation of the 16 datasets
    python -m tdsp_ensemble smote                         # with / without SMOTE on the imbalanced datasets
    python -m tdsp_ensemble explain                       # Shapley values of the best model of each dataset
    python -m tdsp_ensemble export-replay                 # record the runs that the site can play without Docker
"""
from __future__ import annotations

import argparse
import json
import time


def main(argv=None):
    p = argparse.ArgumentParser(prog="tdsp_ensemble", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    j = sub.add_parser("jobs"); j.add_argument("--imputation", default="both", choices=["both", "median", "ann"])
    t = sub.add_parser("train"); t.add_argument("dataset"); t.add_argument("--imputation", default="median",
                                                                           choices=["median", "ann"])
    r = sub.add_parser("run-all"); r.add_argument("--imputation", default="both", choices=["both", "median", "ann"])
    r.add_argument("--skip-done", action="store_true", help="skip runs whose result file already exists")
    sub.add_parser("analyze")
    for name in ("save-models", "log-models", "nested", "smote", "explain"):
        sub.add_parser(name).add_argument("datasets", nargs="*")
    sub.add_parser("export-replay").add_argument("datasets", nargs="*")
    s = sub.add_parser("serve"); s.add_argument("--host", default="0.0.0.0"); s.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)

    if a.cmd == "validate":
        from .validate import validate_all
        out = validate_all()
        print(json.dumps(out["summary"], indent=2))
        for d in out["datasets"]:
            print(f"  {d['status']:5s} {d['dataset_id']:14s} {'; '.join(d['issues']) or '-'}")
    elif a.cmd == "jobs":
        from .train import jobs
        print(json.dumps(jobs(a.imputation), indent=2))
    elif a.cmd == "train":
        from .train import run_dataset
        run_dataset(a.dataset, a.imputation)
    elif a.cmd == "run-all":
        from .train import jobs, run_dataset, run_path
        t0 = time.time()
        todo = jobs(a.imputation)
        for i, job in enumerate(todo, 1):
            if a.skip_done and run_path(job["dataset_id"], job["imputation"]).exists():
                print(f"[{i}/{len(todo)}] skip {job}", flush=True)
                continue
            print(f"[{i}/{len(todo)}]", flush=True)
            run_dataset(job["dataset_id"], job["imputation"])
        print(f"run-all done in {(time.time() - t0) / 60:.1f} min", flush=True)
    elif a.cmd == "analyze":
        from .analysis import analyze
        print(json.dumps(analyze(), indent=2, default=str))
    elif a.cmd == "save-models":
        from . import bundles
        from .datasets import SPECS, get_spec
        for s in ([get_spec(k) for k in a.datasets] or SPECS):
            print(f"  {s.dataset_id}: saved, largest gap with the recorded test scores = {bundles.rebuild(s.dataset_id):.2g}", flush=True)
    elif a.cmd == "log-models":
        from .extras import log_models
        log_models(a.datasets)
    elif a.cmd == "nested":
        from .nested import run_nested
        run_nested(a.datasets or None)
    elif a.cmd == "smote":
        from .smote import run_smote
        run_smote()
    elif a.cmd == "explain":
        from .extras import explain_all
        explain_all(a.datasets)
    elif a.cmd == "export-replay":
        from .replay import export
        export(a.datasets)
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("tdsp_ensemble.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
