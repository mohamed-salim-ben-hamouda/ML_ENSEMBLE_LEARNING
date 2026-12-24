"""Download the 16 raw datasets again (not needed: they are already in DATA/raw)."""
import shutil
from pathlib import Path

import kagglehub
from ucimlrepo import fetch_ucirepo

from config import raw_path

UCI = {"heart2": 45, "liver1": 60, "liver2": 225, "diab1": 529, "diab4": 329, "skin2": 33}
KAGGLE = {
    "heart1": "sid321axn/heart-statlog-cleveland-hungary-final",
    "heart3": "johnsmith88/heart-disease-dataset",
    "heart4": "andrewmvd/heart-failure-clinical-data",
    "liver3": "fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset",
    "diab2": "abdallamahgoub/diabetes",
    "diab3": "tigganeha4/diabetes-dataset-2019",
    "kidney1": "mansoordaku/ckdisease",
    "kidney2": "abhia1999/chronic-kidney-disease",
    "kidney3": "harshghadiya/kidneystone",
    "skin1": "kmader/skin-cancer-mnist-ham10000",
}


def main():
    for name in [*UCI, *KAGGLE]:
        raw_path(name).parent.mkdir(parents=True, exist_ok=True)
    for name, uci_id in UCI.items():
        fetch_ucirepo(id=uci_id).data.original.to_csv(raw_path(name), index=False)
    for name, slug in KAGGLE.items():
        pattern = "HAM10000_metadata.csv" if name == "skin1" else "*.csv"
        source = next(Path(kagglehub.dataset_download(slug)).rglob(pattern))
        shutil.copy(source, raw_path(name))


if __name__ == "__main__":
    main()
