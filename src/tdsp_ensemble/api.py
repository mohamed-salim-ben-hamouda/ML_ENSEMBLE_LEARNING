"""TDSP stage 5 - Deployment: REST API that the n8n workflows call.

n8n runs in its own container and cannot execute Python directly, so the pipeline is exposed over HTTP:

    GET  /health            liveness probe
    GET  /datasets          the 16 datasets (id, disease, rows, missing values)
    POST /validate          workflow 1: data validation + leakage audit
    GET  /jobs              workflow 2: the list of (dataset, imputation) runs to execute
    POST /train             workflow 2: one run  {"dataset_id": "kidney_D13", "imputation": "ann"}
    POST /analyze           workflow 3: cross-dataset statistics + report
    GET  /report            the HTML report
    GET  /results.csv       all results (one row per dataset x imputation x model)

and the interactive site with its live runs (workflow 4):

    GET  /                          the site
    POST /api/runs                  start a live run (through n8n, or directly in Python if n8n is not there)
    GET  /api/runs/{id}/events      its events, as they happen (server-sent events)
    POST /api/runs/{id}/steps/...   one step, called by n8n
    POST /api/runs/{id}/wait        n8n gives the address that resumes its Wait node
    POST /api/runs/{id}/decision    the person approves or rejects the new model
    GET, POST /api/decide/{ds}      example patients; the decision of a model for one patient; the 2D map

Start: ``python -m tdsp_ensemble serve`` or the ``ml-api`` service of docker-compose.
"""
from __future__ import annotations

import asyncio
import json
import time
import traceback
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import flow, tracking
from .config import REPORT_DIR, RESULTS_DIR, SITE_DIR
from .datasets import SPECS, get_spec, load_prepared

app = FastAPI(title="TDSP ensemble-learning pipeline", version="1.0",
              description="Ensemble learning for disease prediction on 16 datasets (Mahajan et al., 2024)")


class TrainRequest(BaseModel):
    dataset_id: str
    imputation: Literal["median", "ann"] = "median"
    skip_if_done: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "time": time.strftime("%Y-%m-%d %H:%M:%S")}


@app.get("/datasets")
def datasets():
    out = []
    for s in SPECS:
        X, y, _ = load_prepared(s)
        out.append({"dataset_id": s.dataset_id, "code": s.code, "article_id": s.article_id, "disease": s.disease,
                    "name": s.name, "rows": int(len(X)), "features": int(X.shape[1]),
                    "positive_rate": round(float(y.mean()), 4), "has_missing": bool(X.isna().any().any()),
                    "target_rule": s.target_rule})
    return {"count": len(out), "datasets": out}


@app.post("/validate")
def validate():
    from .validate import validate_all
    return validate_all()


@app.get("/jobs")
def list_jobs(imputation: Literal["both", "median", "ann"] = "both"):
    from .train import jobs
    j = jobs(imputation)
    return {"count": len(j), "jobs": j}


@app.post("/train")
def train(req: TrainRequest):
    from .train import run_dataset, run_path, summary_path
    try:
        spec = get_spec(req.dataset_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    if req.skip_if_done and run_path(spec.dataset_id, req.imputation).exists():
        s = json.loads(summary_path(spec.dataset_id, req.imputation).read_text())
        return {"status": "skipped (already done)", **_short(s)}
    try:
        s = run_dataset(spec.dataset_id, req.imputation, verbose=True)
    except ValueError as e:                         # e.g. ANN requested on a dataset without missing values
        raise HTTPException(422, str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}") from e
    return {"status": "done", **_short(s)}


def _short(s: dict) -> dict:
    return {k: s.get(k) for k in ("dataset_id", "imputation", "n_rows", "n_features", "best_model_cv_f1",
                                  "best_cv_f1", "best_model_test_f1", "best_test_f1", "duration_s")}


@app.post("/analyze")
def analyze():
    from .analysis import analyze as run_analysis
    try:
        s = run_analysis()
    except FileNotFoundError as e:
        raise HTTPException(409, str(e)) from e
    s["report_url"] = "http://localhost:8000/report"
    return s


@app.get("/report", response_class=HTMLResponse)
def report():
    p = REPORT_DIR / "report.html"
    if not p.exists():
        raise HTTPException(404, "no report yet: call POST /analyze first")
    return HTMLResponse(p.read_text(encoding="utf-8"))


@app.get("/results.csv")
def results_csv():
    p = RESULTS_DIR / "all_results.csv"
    if not p.exists():
        raise HTTPException(404, "no results yet: call POST /analyze first")
    return FileResponse(p, media_type="text/csv", filename="all_results.csv")


# ------------------------------------------------------------------------------------- live runs (site)
class StartRun(BaseModel):
    dataset: str
    driver: Literal["auto", "python"] = "auto"


class StepRequest(BaseModel):
    model: str | None = None


class WaitRequest(BaseModel):
    resume_url: str


class Decision(BaseModel):
    approved: bool


class Patient(BaseModel):
    values: dict[str, float | None]
    model: str | None = None
    x: str | None = None
    y: str | None = None


def _guard(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except flow.FlowError as e:
        raise HTTPException(409, str(e)) from e
    except (KeyError, FileNotFoundError) as e:
        raise HTTPException(404, str(e)) from e


@app.get("/api/datasets")
def site_datasets():
    return {"datasets": flow.list_datasets(), "mlflow": tracking.available(), "models": flow.MODELS}


@app.post("/api/runs")
def start_run(req: StartRun):
    run = _guard(flow.start, req.dataset, req.driver)
    return {"run_id": run.id, "driver": run.driver}


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str):
    run = _guard(flow.get, run_id)

    async def stream():
        sent, idle = 0, 0
        while True:
            while sent < len(run.events):
                yield f"data: {json.dumps(run.events[sent])}\n\n"
                sent, idle = sent + 1, 0
            if run.status in ("done", "failed") and sent == len(run.events):
                return
            await asyncio.sleep(0.1)
            idle += 1
            if idle % 100 == 0:
                yield ": still running\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/runs/{run_id}/steps/{name}")
def run_step(run_id: str, name: Literal["clean", "check", "split", "train", "choose", "explain"], req: StepRequest | None = None):
    return _guard(flow.step, run_id, name, req.model if req else None)


@app.post("/api/runs/{run_id}/wait")
def run_wait(run_id: str, req: WaitRequest):
    return _guard(flow.wait_for_approval, run_id, req.resume_url)


@app.post("/api/runs/{run_id}/decision")
def run_decision(run_id: str, req: Decision):
    return _guard(flow.answer, run_id, req.approved)


@app.get("/api/decide/{dataset}")
def decide_setup(dataset: str):
    return _guard(flow.decide_setup, dataset)


@app.post("/api/decide/{dataset}")
def decide(dataset: str, p: Patient):
    return _guard(flow.decide, dataset, p.values, p.model)


@app.post("/api/decide/{dataset}/map")
def decide_map(dataset: str, p: Patient):
    return _guard(flow.decide_map, dataset, p.values, p.x, p.y)


if SITE_DIR.exists():                                  # last: every other address keeps priority
    app.mount("/", StaticFiles(directory=SITE_DIR, html=True), name="site")
