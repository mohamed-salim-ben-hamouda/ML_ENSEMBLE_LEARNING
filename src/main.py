import argparse
import logging

import pandas as pd

import analysis
import explain
import imputation_check
from config import NAMES, REPORTS_DIR
from tracking import setup_tracking
from training import run_dataset


def main():
    parser = argparse.ArgumentParser(description="Compare ensemble methods on disease datasets.")
    parser.add_argument("datasets", nargs="*", default=NAMES, help="default: all 16")
    names = parser.parse_args().datasets
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("training").setLevel(logging.INFO)
    setup_tracking()
    REPORTS_DIR.mkdir(exist_ok=True)
    for name in names:
        results = pd.DataFrame(run_dataset(name))
        results.to_csv(REPORTS_DIR / f"results_{name}.csv", index=False)
        explain.explain(name)
    if set(names) == set(NAMES):
        analysis.main()
        imputation_check.main()


if __name__ == "__main__":
    main()
