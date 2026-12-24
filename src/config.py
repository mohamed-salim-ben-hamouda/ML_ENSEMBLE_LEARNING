from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "DATA" / "raw"
PROCESSED_DIR = ROOT / "DATA" / "PROCESSED"
REPORTS_DIR = ROOT / "REPORTS"

NAMES = ["heart1", "heart2", "heart3", "heart4", "liver1", "liver2", "liver3",
         "diab1", "diab2", "diab3", "diab4", "kidney1", "kidney2", "kidney3",
         "skin1", "skin2"]

# columns filled for one type of cancer only, or known after the diagnosis
LIVER3_LEAKS = ["HCC_TNM_Stage", "HCC_BCLC_Stage", "Size", "Treatment_grps", "Survival_fromMDM",
                "Alive_Dead", "Bleed", "Surveillance_programme", "Cirrhosis", "Etiology",
                "Prev_known_cirrhosis"]
YESNO = {"Yes": 1, "No": 0, "Male": 1, "Female": 0, "Positive": 1, "Negative": 0}
DX = {"nv": 0, "mel": 1, "bkl": 2, "bcc": 3, "akiec": 4, "vasc": 5, "df": 6}

# target: raw target column (default "target"); map: raw value -> class
RULES = {
    "heart1": {"dedup": True, "nan": {"cholesterol": [0], "ST slope": [0], "resting bp s": [0]}},
    "heart2": {"target": "num", "map": {0: 0, 1: 1, 2: 1, 3: 1, 4: 1}},
    "heart3": {"dedup": True, "nan": {"ca": [4], "thal": [0]}, "map": {0: 1, 1: 0}},
    "heart4": {"target": "DEATH_EVENT", "drop": ["time"]},  # follow-up time = leakage
    "liver1": {"dedup": True, "target": "selector", "map": {1: 0, 2: 1}},
    "liver2": {"dedup": True, "target": "Selector", "map": {1: 1, 2: 0}},
    # liver3: every patient has a cancer. Y = hepatocellular (HCC), N = bile ducts (ICC)
    "liver3": {"target": "Cancer", "map": {"N": 0, "Y": 1}, "drop": LIVER3_LEAKS,
               "max_missing": 0.5, "encoding": "latin-1"},
    "diab1": {"dedup": True, "target": "class", "map": {"Positive": 1, "Negative": 0},
              "yesno": True},
    "diab2": {"target": "Outcome", "nan": {c: [0] for c in
              ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]}},
    "diab3": {"dedup": True, "target": "Diabetic", "map": {"no": 0, "yes": 1},
              "strip": True, "lower": True,
              "fix": {"RegularMedicine": {"o": "no"}, "Pdiabetes": {"0": "no"}}},
    "diab4": {"dedup": True, "target": "Class"},
    "kidney1": {"target": "classification", "map": {"ckd": 1, "notckd": 0}, "drop": ["id"],
                "strip": True, "numeric": ["pcv", "wc", "rc"],
                "nan": {"sod": [4.5], "pot": [39, 47]}},
    # kidney2: the author of the file replaced the missing values by the column mean
    "kidney2": {"target": "Class", "nan": {"Bp": [76], "Bu": [57], "Sc": [3.07], "Sod": [137.53],
                "Pot": [4.63], "Hemo": [12.53], "Wbcc": [8406], "Rbcc": [4.71], "Htn": [0.37]}},
    "kidney3": {"drop": ["Unnamed: 0"]},
    "skin1": {"target": "dx", "map": DX, "drop": ["image_id", "dx_type"],  # dx_type = leakage
              "strip": True, "lower": True,
              "nan": {"sex": ["unknown"], "localization": ["unknown"]},
              "columns_map": {"sex": {"male": 1, "female": 0}}},
    "skin2": {"target": "class", "map": {i: i - 1 for i in range(1, 7)}, "numeric": ["age"]},
}
# best accuracy reported by the reference article (Table 3)
ARTICLE = dict(zip(NAMES, [0.96, 0.89, 1.00, 0.99, 0.82, 0.80, 1.00, 0.99, 0.80, 0.97, 0.72,
                           1.00, 1.00, 1.00, 1.00, 0.97]))
SEED = 42


def raw_path(name):
    if name.startswith("diab"):
        return RAW_DIR / "diabete" / f"diabetes{name[-1]}.csv"
    return RAW_DIR / name[:-1] / f"{name}.csv"
