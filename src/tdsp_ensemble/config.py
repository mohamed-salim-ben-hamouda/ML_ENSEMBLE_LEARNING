"""Paths and global constants shared by every module."""
from pathlib import Path
import os

# Repository root: two levels above this file (src/tdsp_ensemble/config.py)
ROOT = Path(os.environ.get("TDSP_ROOT", Path(__file__).resolve().parents[2]))

RAW_DIR = ROOT / "DATA" / "raw"
OUTPUTS = ROOT / "outputs"
RUNS_DIR = OUTPUTS / "runs"              # one CSV per (dataset x imputation) run
FIG_DIR = OUTPUTS / "figures"
REPORT_DIR = OUTPUTS / "reports"
CACHE_DIR = OUTPUTS / ".cache"           # joblib cache of fitted imputers (speeds up the grid search)
RESULTS_DIR = ROOT / "results"           # committed: merged results + summaries
DOCS_DIR = ROOT / "docs"

for _d in (RUNS_DIR, FIG_DIR, REPORT_DIR, CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MEMBER = os.environ.get("TDSP_MEMBER", "Mohamed Allani")
IMPUTATIONS = ("median", "ann")
