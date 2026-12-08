"""Command-line entry point: the same steps the n8n workflows trigger through the API.

    python -m tdsp_ensemble validate                      # workflow 1: data validation + leakage audit
    python -m tdsp_ensemble jobs                          # list the (dataset x imputation) runs
    python -m tdsp_ensemble train kidney_D13 --imputation ann
    python -m tdsp_ensemble run-all [--imputation both]   # workflow 2 without n8n
    python -m tdsp_ensemble analyze                       # workflow 3: statistics + report
    python -m tdsp_ensemble serve [--port 8000]           # REST API used by n8n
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
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("tdsp_ensemble.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
