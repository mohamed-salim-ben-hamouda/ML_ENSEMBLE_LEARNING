# Ensemble learning for disease prediction — 16 datasets, TDSP pipeline automated with n8n

AML Project 2 (Ensemble Learning – Classification). Reproduces and extends the comparison of
Mahajan et al. (2024), *A comparative evaluation of machine learning ensemble approaches for disease prediction
using multiple datasets*, Health and Technology 14(3), 597–613, https://doi.org/10.1007/s12553-024-00835-w

- **16 datasets** (heart, liver, diabetes, kidney, skin), each cleaned, validated and audited for leakage;
- **8 models** with the group's common protocol v1.0: Bagging, Random Forest, Gradient Boosting, AdaBoost,
  XGBoost, Stacking + decision tree and logistic regression as references;
- **2 imputation strategies** for missing values: median (group protocol) vs an **ANN imputer** (MLP-based MICE);
- **cross-dataset statistics**: mean ranks, Friedman + Nemenyi, Wilcoxon, Spearman (RQ1–RQ4);
- **extra checks**: nested cross-validation, SMOTE, Shapley values, comparison with the article;
- **automation**: four **n8n** workflows drive a Python REST API, all in Docker;
- **MLflow** keeps every trained model, and a person approves the one to use;
- **an interactive site** shows the whole process, from the raw file to the decision for one patient.

Methodology: **Team Data Science Process (TDSP)**.

| TDSP stage | In this repository | n8n |
|---|---|---|
| Business Understanding | [`docs/project/charter.md`](docs/project/charter.md) | |
| Data Acquisition & Understanding | `src/tdsp_ensemble/datasets.py`, `validate.py`, [`docs/data_report/`](docs/data_report) | workflow 1 |
| Modeling | `protocol.py`, `imputers.py`, `train.py` | workflow 2 |
| Deployment | `api.py`, `flow.py`, `decision.py`, `tracking.py`, `site/`, `Dockerfile`, `docker-compose.yml`, `n8n/workflows/` | workflow 4 |
| Customer Acceptance | `analysis.py`, `extras.py`, `nested.py`, `smote.py`, [`docs/model/model_report.md`](docs/model/model_report.md), [`docs/project/exit_report.md`](docs/project/exit_report.md) | workflow 3 |

## Architecture

```
            ┌──────────────── docker compose ────────────────┐
 browser ──►│  n8n  :5678                   ml-api  :8000    │
            │  1 Data validation   ──HTTP──► POST /validate  │
            │  2 Experiments       ──HTTP──► GET /jobs        │
            │     (loop, retry)    ──HTTP──► POST /train (×27)│
            │  3 Analysis/report   ──HTTP──► POST /analyze    │
            │  4 Live run of the   ──HTTP──► POST /api/runs/… │
            │    site (approval)   ◄──────── site at /        │
            │                      mlflow :5000 ◄── ml-api    │
            └───────────────────────────────────┬────────────┘
                                                 │ volumes
                     DATA/raw (read only) · outputs/ (runs, figures, report.html)
                     results/ (all_results.csv, summary.json) · docs/ (generated reports)
```

n8n runs in its own container and cannot execute Python, so the pipeline is a FastAPI service that n8n calls.

## Quick start with Docker (recommended)

Requirements: Docker Desktop.

```bash
docker compose up -d --build              # builds ml-api, starts n8n + ml-api + mlflow (first build: about 10 min)
```

- **Site: http://localhost:8000**
- n8n: http://localhost:5678 (first visit: create the local owner account)
- MLflow: http://localhost:5000
- API documentation: http://localhost:8000/docs · report: http://localhost:8000/report

Import the workflows (once), then publish workflow 4, which the site calls:

```bash
# Git Bash on Windows: prefix with MSYS_NO_PATHCONV=1 so /workflows is not rewritten into a Windows path
docker exec tdsp-n8n n8n import:workflow --separate --input=/workflows
docker exec tdsp-n8n n8n publish:workflow --id=TdspLiveRun00001 && docker restart tdsp-n8n
```

Then, in n8n, open a workflow and click **Execute workflow**:

| Workflow | What it does | Duration |
|---|---|---|
| **01 – Data validation** | Checks the 16 datasets (rows and class counts vs the article, preparation, quality, leakage audit). Output: one item per dataset, *Valid* / *Needs attention*; `docs/data_report/data_summary.md` | ~10 s |
| **02 – Experiment orchestration** | Validates first (stops if a dataset is unusable), gets the 27 jobs (16 datasets × median + 11 datasets with missing values × ANN), trains the 8 models of each job one at a time (retry once; a failure does not stop the loop), then runs the analysis. `skip_if_done = true` (node *Settings*) resumes an interrupted run | ~30–60 min (31 min measured, 12 cores) |
| **03 – Aggregation & statistics report** | Merges all runs, answers RQ1–RQ4, writes the report. Output: a readable summary + report link | ~30 s |
| **04 – Live run for the site** | Started by the site, not by hand: clean, check, split, train the 8 models, choose, **wait for a person to approve or reject**, explain | 40 s to 2 min, depending on the dataset |

The workflows can also be run without the UI:
`docker exec -e N8N_RUNNERS_BROKER_PORT=5680 tdsp-n8n n8n execute --id TdspValidate0001` (ids: `TdspValidate0001`, `TdspExperiment01`, `TdspAnalysis0001`).

**Using an existing n8n instance instead:** the compose file uses its own volume (`tdsp_n8n_data`) so an existing
instance is never modified. To use yours, follow the comment at the bottom of `docker-compose.yml`; the workflows
only need to reach the API at `http://ml-api:8000` (same Docker network) — from another network, change the
URLs in the HTTP nodes to `http://host.docker.internal:8000`.

## The site

Choose a dataset, then **Start a live run** (n8n trains the 8 models while you watch) or **Play the recording**.

| Step | What you see |
|---|---|
| Clean | the rows of the file, and the repeated ones leaving it; why each rule exists |
| Check | every column passes a gate; the ones only known after the diagnosis are rejected |
| Split | 80 % to learn, 20 % hidden for the final test |
| Train | the 8 models and their 5 practice exams, for 5 metrics |
| Choose | the new model against the approved one; **Approve** or **Reject** |
| Explain | what the model looks at (Shapley values) |
| Decide | one patient: the real decision steps of each model, a 2D map of the risk, the reasons, and the effect of the decision limit |

- **Without Docker:** open `site/index.html`. Six recorded runs work offline (heart3, heart4, diabetes2, kidney2, liver3, skin2).
- **If n8n does not answer,** the site says so and Python runs the same steps.
- The first time on a new computer, train and save the models before using *Decide* on a dataset that was not run live: `python -m tdsp_ensemble save-models`.
- School project: the risks shown are not medical advice.

## Without Docker (local Python)

Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
set PYTHONPATH=src                          # Linux/macOS / Git Bash: export PYTHONPATH=src

python -m tdsp_ensemble validate            # workflow 1
python -m tdsp_ensemble jobs                # the 27 runs
python -m tdsp_ensemble train kidney_D13 --imputation ann
python -m tdsp_ensemble run-all             # workflow 2 without n8n (add --skip-done to resume)
python -m tdsp_ensemble analyze             # workflow 3
python -m tdsp_ensemble serve               # the REST API and the site on :8000
pytest -q                                   # 50 checks, about 25 s

python -m tdsp_ensemble save-models         # refit the tuned models and keep them for the site
python -m tdsp_ensemble log-models          # send the finished runs to MLflow
python -m tdsp_ensemble nested              # nested cross-validation (~25 min)
python -m tdsp_ensemble smote               # SMOTE test on the imbalanced datasets
python -m tdsp_ensemble explain             # Shapley values of the best models
python -m tdsp_ensemble export-replay       # record the runs played by site/index.html
```

Dataset keys accept the group id (`kidney_D13`), the file code (`kidney2`) or the article id (`D13`).

## REST API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/datasets` | the 16 datasets (rows, features, missing values, target rule) |
| POST | `/validate` | data validation + leakage audit |
| GET | `/jobs?imputation=both` | list of (dataset, imputation) runs |
| POST | `/train` | `{"dataset_id": "kidney_D13", "imputation": "ann", "skip_if_done": false}` |
| POST | `/analyze` | cross-dataset statistics + report |
| GET | `/report`, `/results.csv` | HTML report, all results |
| POST | `/api/runs` | start a live run: `{"dataset": "heart3"}`; events at `/api/runs/{id}/events` |
| POST | `/api/runs/{id}/steps/{step}`, `/wait`, `/decision` | used by workflow 4 and by the Approve / Reject buttons |
| POST | `/api/decide/{dataset}`, `/api/decide/{dataset}/map` | decision steps, reasons and 2D risk map for one patient |

## Experimental protocol (identical to the group's common block v1.0)

- 80/20 split, stratified, seed 42; GridSearchCV on F1 with 5 stratified folds, **on the training set only**;
  test-set evaluation (accuracy, precision, recall, F1, ROC-AUC, AUPRC) + 5-fold CV of the tuned model.
- Pipeline: imputer → `StandardScaler` → classifier. Imputer = `SimpleImputer(median)` (group) or `ANNImputer`.
- `ANNImputer` (`src/tdsp_ensemble/imputers.py`): MICE where every incomplete feature is predicted from the
  others by an MLP (32 → 16 neurons, ReLU, L2 = 1e-3, early stopping, inputs **and** target standardised),
  10 rounds; imputed values clipped to the training range, discrete features rounded to an observed value.
  Fitted inside each training fold, never on test data.
- Extra outputs per run: test confusion counts; for the best-CV model, a threshold tuned out-of-fold for 90 % recall;
  for ANN runs, the imputation error (NRMSE) of median vs ANN on hidden observed values.

## Outputs

| Path | Content | Committed |
|---|---|---|
| `results/all_results.csv` | one row per dataset × imputation × model (group format + `imputation`, `missing_pct`, `test_tp/fp/fn/tn`) | yes |
| `results/summary.json`, `results/table_*.csv` | analysis summary and tables | yes |
| `docs/data_report/data_summary.md`, `docs/model/model_report.md` | generated reports | yes |
| `results/nested_cv.csv`, `smote_comparison.csv`, `explainability.csv` | extra checks | yes |
| `site/data/replays.js` | recorded runs for the site | yes |
| `outputs/runs/`, `outputs/figures/`, `outputs/reports/report.html`, `outputs/models/` | raw runs, figures, full HTML report, saved models | no (re-generated) |

## Datasets

All from Kaggle (https://www.kaggle.com/datasets) and the UCI repository (https://archive.ics.uci.edu/), as listed
in the article; sources and cleaning decisions per dataset: [`docs/data_report/data_dictionary.md`](docs/data_report/data_dictionary.md).
