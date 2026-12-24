# Ensemble Learning for Disease Prediction

Comparison of 12 ensemble methods (Bagging, Random Forest, Boosting, AdaBoost, XGBoost, Stacking and variants) and 2 simple reference models on 16 medical datasets, following the TDSP method.
Reference article: Mahajan et al. (2024), https://doi.org/10.1007/s12553-024-00835-w

## Install (Python 3.13)
```
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
If PowerShell blocks the activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then try again. On Linux / macOS: `python3 -m venv .venv` and `source .venv/bin/activate`.

## Run
| Command (from the project folder) | What it does | Time (2 cores) |
|---|---|---|
| `python src/main.py heart4` | One dataset: training, MLflow, XAI | about 1 to 2 min |
| `python src/main.py` | The 16 datasets + DS3, ranking, tests, recommendations, imputation check | about 40 min |
| `python src/analysis.py` | Only the analysis, from the saved results | seconds |
| `python src/imputation_check.py` | Only the comparison of the imputation techniques | about 4 min |
| `python -m pytest` | 20 automatic checks (leakage, duplicates, imputation...) | seconds |
| `python -m notebook Ensemble_learning.ipynb` | Opens the notebook in the browser | - |
| `python src/data_cleaning.py` | Writes the cleaned files in `DATA/PROCESSED` | seconds |
| `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` | MLflow dashboard (after a first run) | - |

`Ensemble_learning.ipynb` is the full TDSP report (Phases 1 to 5). It reads `REPORTS/`, already filled, so it runs in a few seconds. `data_cleaning.ipynb` explains the cleaning dataset by dataset. The notebooks contain 58 and 31 lines of code: the rest is in `src/`.

`mlflow.db` and `mlruns/` are created by the first run. Do not share them: they contain the paths of your own computer.

## Files
| File | Role |
|---|---|
| `src/config.py` | Paths, cleaning rules, article scores |
| `src/data_understanding.py` | Phase 2: description of the raw data |
| `src/download.py` | Downloads the raw data again (not needed) |
| `src/data_cleaning.py` | Cleaning |
| `src/preprocessing.py` | Encode -> scale -> consensus imputation -> SMOTE |
| `src/models.py` | The 12 ensembles and the 2 reference models |
| `src/training.py` | Split, nested cross-validation, metrics, threshold for 90 % recall (DS1, DS2) |
| `src/tracking.py` | MLflow and champion / challenger |
| `src/explain.py` | XAI (SHAP) |
| `src/analysis.py` | Ranking, statistical tests, DS3, recommendation, comparison with the article |
| `src/imputation_check.py` | Consensus imputation against median, KNN, iterative and ANN |
| `src/main.py` | Runs everything |
| `tests/test_project.py` | Automatic checks |

## Results (`REPORTS/`)
`results_<dataset>.csv` (all metrics and confusion matrices), `ranking.csv`, `recommendations.csv`, `characteristics.csv`, `ds3_influence.csv`, `vs_article.csv`, `vs_reference.csv`, `imputation.csv`, `confusion_matrices.png`, `XAI/` (2 figures and 1 table per dataset).

## Data
UCI (https://archive.ics.uci.edu/) and Kaggle (https://www.kaggle.com/datasets/). The exact source of each dataset is in `src/download.py`. The raw files are already in `DATA/raw`; to download them again: `pip install ucimlrepo kagglehub`, then `python src/download.py`.
