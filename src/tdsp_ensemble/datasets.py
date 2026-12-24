"""TDSP stage 2 - Data Acquisition & Understanding.

Registry of the 16 datasets of the reference article and one preparation function per dataset.
Every preparation function returns ``(X, y)`` where X is a fully numeric DataFrame (NaN allowed:
missing values are imputed inside the model pipeline, on training data only) and y is a 0/1 Series
with 1 = disease. Preparation never learns anything from the data (no statistics are computed),
so running it before the train/test split does not leak information.

Group rules applied to every dataset (same as the members' notebooks):
  * labels harmonised, codes that mean "missing" turned into NaN;
  * rows without a target dropped;
  * exact duplicates dropped before the split (a copy in train and one in test inflates scores);
  * binary -> 0/1, ordinal -> ordered integers, nominal -> one-hot (NaN kept so it can be imputed);
  * identifier and leaking columns dropped (documented per dataset).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .config import RAW_DIR


# --------------------------------------------------------------------------------------------- helpers
def read_csv(path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, low_memory=False, encoding="latin-1")


def clean_text(s: pd.Series) -> pd.Series:
    """Strip spaces/tabs, lower-case, '?' and empty strings -> NaN."""
    out = s.astype("string").str.replace("\t", "", regex=False).str.strip().str.lower()
    return out.replace({"?": pd.NA, "": pd.NA})


def onehot(df: pd.DataFrame, col: str, prefix: str | None = None) -> pd.DataFrame:
    """One-hot encode a nominal column. A missing value gives NaN in every dummy (so it can be imputed)."""
    s = df[col]
    d = pd.get_dummies(s.astype("string"), prefix=prefix or col, dtype=float)
    d.loc[s.isna()] = np.nan
    return pd.concat([df.drop(columns=col), d], axis=1)


def zeros_to_nan(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        df.loc[df[c] == 0, c] = np.nan
    return df


def finish(df: pd.DataFrame, target: str, log: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Drop rows without target, drop exact duplicates, split X / y."""
    n0 = len(df)
    df = df.dropna(subset=[target])
    if len(df) < n0:
        log.append(f"{n0 - len(df)} rows without target dropped")
    n0 = len(df)
    df = df.drop_duplicates()
    if len(df) < n0:
        log.append(f"{n0 - len(df)} exact duplicates dropped")
    X = df.drop(columns=target).astype(float).reset_index(drop=True)
    y = df[target].astype(int).reset_index(drop=True)
    return X, y


YES_NO = {"yes": 1, "no": 0}


# ------------------------------------------------------------------------------- preparation per dataset
def prep_heart1(df, log):
    # Statlog + Cleveland + Hungary (+ Switzerland, Long Beach). 0 is impossible for cholesterol, blood
    # pressure and ST slope (coded 1-3): it is the missing-value code of the source databases.
    df = zeros_to_nan(df, ["cholesterol", "resting bp s", "ST slope"])
    log.append("cholesterol / resting bp / ST slope = 0 -> NaN")
    df = onehot(onehot(df, "chest pain type", "cp"), "resting ecg", "restecg")
    return finish(df, "target", log)


def prep_heart2(df, log):
    # UCI Cleveland: num 0 = no disease, 1-4 = disease (article: binary)
    df = df.copy()
    df["num"] = (df["num"] > 0).astype(int)
    log.append("target = num > 0")
    for c in ["cp", "restecg", "thal"]:
        df = onehot(df, c)
    return finish(df, "num", log)


def prep_heart3(df, log):
    # Kaggle version of Cleveland (many duplicated rows). ca = 4 and thal = 0 are invalid codes.
    # Its label is inverted: the 302 patients shared with UCI Cleveland (heart2) all have target = 1
    # where UCI says "no disease" (num = 0) -> flipped so that 1 = disease, as in every other dataset.
    df = df.copy()
    df["target"] = 1 - df["target"]
    log.append("target flipped: raw 1 = healthy (checked against UCI Cleveland) -> 1 = disease")
    df.loc[df["ca"] == 4, "ca"] = np.nan
    df.loc[df["thal"] == 0, "thal"] = np.nan
    log.append("ca = 4 and thal = 0 (invalid codes) -> NaN")
    for c in ["cp", "restecg", "thal"]:
        df = onehot(df, c)
    return finish(df, "target", log)


def prep_heart4(df, log):
    # Heart failure clinical records. `time` = follow-up length, which ends when the patient dies:
    # it is only known after the outcome (target leakage) -> dropped.
    df = df.drop(columns="time")
    log.append("`time` (follow-up period, known only after the outcome) dropped: leakage")
    return finish(df, "DEATH_EVENT", log)


def prep_liver1(df, log):
    # BUPA liver disorders. The article's target is `selector` (counts 145 / 200). The UCI page warns that
    # `selector` is a train/test split indicator, not a diagnosis: kept for comparability, flagged.
    df = df.copy()
    df["selector"] = (df["selector"] == 1).astype(int)
    log.append("target = selector == 1 (article's choice; see caveat)")
    return finish(df, "selector", log)


def prep_liver2(df, log):
    # Indian Liver Patient Dataset: Selector 1 = liver patient, 2 = not
    df = df.copy()
    df["Selector"] = (df["Selector"] == 1).astype(int)
    df["Gender"] = clean_text(df["Gender"]).map({"male": 1, "female": 0})
    return finish(df, "Selector", log)


LIVER3_FEATURES = ["Year", "Month", "Mode_Presentation", "Age", "Gender", "Size", "PS"]


def prep_liver3(df, log):
    # All patients have a primary liver cancer: Cancer = Y is hepatocellular carcinoma (HCC), N is
    # intrahepatic cholangiocarcinoma (ICC). HCC-only columns (HCC staging, etiology, cirrhosis,
    # surveillance...) are empty for every ICC patient -> their missingness IS the label. Treatment and
    # survival columns are known only after the diagnosis. Only features recorded for both cancer types
    # at presentation are kept.
    df = df.copy()
    df["Cancer"] = clean_text(df["Cancer"]).map({"y": 1, "n": 0})
    X = df[LIVER3_FEATURES + ["Cancer"]].copy()
    X["Year"] = clean_text(X["Year"]).map({"prepandemic": 0, "pandemic": 1})
    X["Gender"] = clean_text(X["Gender"]).map({"m": 1, "f": 0})
    X["Mode_Presentation"] = clean_text(X["Mode_Presentation"])
    X = onehot(X, "Mode_Presentation", "presentation")
    log.append(f"kept {len(LIVER3_FEATURES)} presentation features; {df.shape[1] - 1 - len(LIVER3_FEATURES)} "
               "HCC-only / post-diagnosis columns dropped (leakage)")
    return finish(X, "Cancer", log)


def prep_diabetes1(df, log):
    # Early-stage diabetes risk prediction (Sylhet): symptoms Yes/No
    df = df.copy()
    mapping = {"yes": 1, "no": 0, "male": 1, "female": 0, "positive": 1, "negative": 0}
    for c in df.columns:
        if c != "age":
            df[c] = clean_text(df[c]).map(mapping)
    return finish(df, "class", log)


def prep_diabetes2(df, log):
    # Pima Indians: 0 is impossible for these measures, it is the missing-value code
    cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df = zeros_to_nan(df, cols)
    log.append("0 -> NaN in " + ", ".join(cols))
    return finish(df, "Outcome", log)


DIAB3_ORD = {
    "Age": {"less than 40": 0, "40-49": 1, "50-59": 2, "60 or older": 3},
    "PhysicallyActive": {"none": 0, "less than half an hr": 1, "more than half an hr": 2, "one hr or more": 3},
    "JunkFood": {"occasionally": 0, "often": 1, "very often": 2, "always": 3},
    "Stress": {"not at all": 0, "sometimes": 1, "very often": 2, "always": 3},
    "BPLevel": {"low": 0, "normal": 1, "high": 2},
    "UriationFreq": {"not much": 0, "quite often": 1},
}
DIAB3_FIX = {"RegularMedicine": {"o": "no"}, "Pdiabetes": {"0": "no"}}   # typos seen in the raw file
DIAB3_BIN = {"yes": 1, "no": 0, "male": 1, "female": 0}


def prep_diabetes3(df, log):
    # Diabetes Dataset 2019 (Tigga & Garg): lifestyle questionnaire, inconsistent labels
    df = df.copy()
    txt = df.select_dtypes(exclude="number").columns
    for c in txt:
        df[c] = clean_text(df[c])
        if c in DIAB3_FIX:
            df[c] = df[c].replace(DIAB3_FIX[c])
        df[c] = df[c].map(DIAB3_ORD.get(c, DIAB3_BIN)).astype(float)
    log.append("labels harmonised (case, spaces, typos 'o' and '0')")
    return finish(df, "Diabetic", log)


def prep_diabetes4(df, log):
    # Diabetic Retinopathy Debrecen: all numeric
    return finish(df.copy(), "Class", log)


KIDNEY1_BIN = {"rbc": {"normal": 1, "abnormal": 0}, "pc": {"normal": 1, "abnormal": 0},
               "pcc": {"present": 1, "notpresent": 0}, "ba": {"present": 1, "notpresent": 0},
               "htn": YES_NO, "dm": YES_NO, "cad": YES_NO, "pe": YES_NO, "ane": YES_NO,
               "appet": {"good": 1, "poor": 0}}


def prep_kidney1(df, log):
    # UCI Chronic Kidney Disease (full version): tabs and spaces in labels, numbers stored as text
    df = df.drop(columns="id").copy()
    for c in ["pcv", "wc", "rc"]:
        df[c] = pd.to_numeric(clean_text(df[c]), errors="coerce")
    # sodium 4.5 and potassium 39 / 47 mEq/L are not compatible with life: typing errors -> missing
    impossible = {"sod": df["sod"] < 50, "pot": df["pot"] > 20}
    n = sum(int(hit.sum()) for hit in impossible.values())
    for c, hit in impossible.items():
        df.loc[hit, c] = np.nan
    log.append(f"{n} impossible sodium / potassium values -> NaN")
    for c, m in KIDNEY1_BIN.items():
        df[c] = clean_text(df[c]).map(m)
    df["classification"] = clean_text(df["classification"]).map({"ckd": 1, "notckd": 0})
    log.append("`id` dropped; labels cleaned (tabs/spaces); pcv/wc/rc converted to numbers")
    return finish(df, "classification", log)


# kidney2: missing values were filled with the column mean before upload (values repeated many times)
KIDNEY2_PLACEHOLDERS = {"Sc": 3.07, "Sod": 137.53, "Pot": 4.63, "Hemo": 12.53, "Wbcc": 8406.0,
                        "Rbcc": 4.71, "Htn": 0.37}


def prep_kidney2(df, log):
    df = df.copy()
    n = 0
    for c, v in KIDNEY2_PLACEHOLDERS.items():
        hit = np.isclose(df[c], v)
        n += int(hit.sum())
        df.loc[hit, c] = np.nan
    log.append(f"{n} mean-imputed placeholders turned back into NaN")
    return finish(df, "Class", log)


def prep_kidney3(df, log):
    # Kidney stone prediction from urine analysis
    df = df.drop(columns="Unnamed: 0")
    log.append("index column dropped")
    return finish(df, "target", log)


SKIN1_MALIGNANT = {"mel", "bcc", "akiec"}


def prep_skin1(df, log, with_dx_type: bool = False):
    # HAM10000 metadata. Several images per lesion -> one row per lesion. `dx_type` (how the diagnosis was
    # confirmed) is leakage: every malignant lesion is histo-confirmed. Target: mel/bcc/akiec vs benign.
    n0 = len(df)
    df = df.drop_duplicates(subset="lesion_id", keep="first").copy()
    log.append(f"{n0 - len(df)} extra images of the same lesion dropped (one row per lesion)")
    X = pd.DataFrame({"age": df["age"].astype(float),
                      "sex_male": clean_text(df["sex"]).map({"male": 1, "female": 0}),
                      "localization": clean_text(df["localization"]).replace({"unknown": pd.NA})})
    X = onehot(X, "localization", "loc")
    if with_dx_type:
        X = pd.concat([X, pd.get_dummies(df["dx_type"], prefix="dxtype", dtype=float).set_axis(X.index)], axis=1)
    else:
        log.append("`dx_type` dropped (leakage); `lesion_id`, `image_id` dropped (identifiers)")
    X["malignant"] = df["dx"].isin(SKIN1_MALIGNANT).astype(int).values
    log.append("target = dx in {mel, bcc, akiec}")
    # no exact-duplicate removal here: different lesions may share age/sex/site, they are distinct cases
    X = X.reset_index(drop=True)
    return X.drop(columns="malignant").astype(float), X["malignant"].astype(int)


def prep_skin2(df, log):
    # UCI Dermatology: 6 erythemato-squamous diseases. Target: psoriasis (class 1) vs the 5 others.
    df = df.copy()
    df["class"] = (df["class"] == 1).astype(int)
    log.append("target = class == 1 (psoriasis) vs the 5 other diseases")
    return finish(df, "class", log)


# ------------------------------------------------------------------------------------------- registry
@dataclass
class DatasetSpec:
    code: str                    # our code = file name (heart1 ...)
    article_id: str              # D1 ... D16
    disease: str
    folder: str
    name: str
    source: str
    target: str                  # raw target column
    article_rows: int
    article_counts: tuple | None  # class counts in the article's Table 2 (None = multiclass)
    target_rule: str
    prepare: Callable
    notes: list[str] = field(default_factory=list)
    # features flagged by the leakage audit, reviewed by a human and kept: feature -> reason
    reviewed: dict[str, str] = field(default_factory=dict)

    @property
    def dataset_id(self) -> str:          # unique id used in the group results: disease + article id
        return f"{self.disease}_{self.article_id}"

    @property
    def path(self):
        return RAW_DIR / self.folder / f"{self.code}.csv"


SPECS = [
    DatasetSpec("heart1", "D1", "heart", "heart", "Heart Disease Dataset (Comprehensive)",
                "Kaggle sid321axn/heart-statlog-cleveland-hungary-final", "target", 1190, (629, 561),
                "1 = heart disease", prep_heart1),
    DatasetSpec("heart2", "D2", "heart", "heart", "Heart Disease (Cleveland)", "UCI 45", "num", 303, (165, 138),
                "1 = num > 0 (any narrowing)", prep_heart2,
                ["UCI version: 139 / 164 instead of the article's 165 / 138 (Kaggle version)"]),
    DatasetSpec("heart3", "D3", "heart", "heart", "Heart Disease Dataset", "Kaggle johnsmith88/heart-disease-dataset",
                "target", 1025, (526, 499), "1 = heart disease (raw target = 0)", prep_heart3,
                ["70 % of the rows are exact duplicates: only 302 unique patients",
                 "Raw label inverted: opposite to UCI Cleveland (heart2) for the 302 shared patients"]),
    DatasetSpec("heart4", "D4", "heart", "heart", "Heart Failure Clinical Records",
                "Kaggle andrewmvd/heart-failure-clinical-data", "DEATH_EVENT", 299, (96, 203),
                "1 = death during follow-up", prep_heart4,
                ["Outcome (death), not a diagnosis", "`time` dropped: leakage"]),
    DatasetSpec("liver1", "D5", "liver", "liver", "Liver Disorders (BUPA)", "UCI 60", "selector", 345, (200, 145),
                "1 = selector == 1 (article)", prep_liver1,
                ["UCI states `selector` is a train/test indicator, not a diagnosis; it is nevertheless predictable "
                 "(CV ROC-AUC ~0.80), so the split was not random: what is predicted is not a validated diagnosis"]),
    DatasetSpec("liver2", "D6", "liver", "liver", "Indian Liver Patient Dataset", "UCI 225", "Selector", 583,
                (167, 416), "1 = liver patient", prep_liver2),
    DatasetSpec("liver3", "D7", "liver", "liver", "COVID-19 Effect on Liver Cancer",
                "Kaggle fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset", "Cancer", 450, (310, 140),
                "1 = hepatocellular carcinoma (Cancer = Y), 0 = cholangiocarcinoma", prep_liver3,
                ["Every patient has liver cancer: the task is HCC vs ICC",
                 "HCC-only and post-diagnosis columns dropped (their missingness is the label)"]),
    DatasetSpec("diabetes1", "D8", "diabetes", "diabete", "Early-stage diabetes risk prediction", "UCI 529",
                "class", 520, (320, 200), "1 = Positive", prep_diabetes1,
                ["52 % exact duplicates"]),
    DatasetSpec("diabetes2", "D9", "diabetes", "diabete", "Pima Indians Diabetes", "Kaggle abdallamahgoub/diabetes",
                "Outcome", 768, (268, 500), "1 = diabetic", prep_diabetes2,
                ["Zeros used as missing-value code"]),
    DatasetSpec("diabetes3", "D10", "diabetes", "diabete", "Diabetes Dataset 2019",
                "Kaggle tigganeha4/diabetes-dataset-2019", "Diabetic", 952, (267, 685), "1 = yes", prep_diabetes3,
                ["65 % exact duplicates", "1 row without target"]),
    DatasetSpec("diabetes4", "D11", "diabetes", "diabete", "Diabetic Retinopathy Debrecen", "UCI 329", "Class",
                1151, (611, 540), "1 = signs of retinopathy", prep_diabetes4),
    DatasetSpec("kidney1", "D12", "kidney", "kidney", "Chronic Kidney Disease (UCI full)", "Kaggle mansoordaku/ckdisease",
                "classification", 400, (150, 250), "1 = ckd", prep_kidney1,
                ["Heavy missingness (up to 38 % per column)"],
                reviewed={"sg": "urine specific gravity is a classic CKD marker", "htn": "hypertension is a cause and sign of CKD", "dm": "diabetes is the leading cause of CKD", "appet": "poor appetite is a uraemia symptom"}),
    DatasetSpec("kidney2", "D13", "kidney", "kidney", "Chronic Kidney Disease (13 features)",
                "Kaggle abhia1999/chronic-kidney-disease", "Class", 400, (250, 150), "1 = ckd", prep_kidney2,
                ["Missing values hidden by a mean imputation before upload (restored as NaN)"],
                reviewed={"Sg": "urine specific gravity is a classic CKD marker",
                          "Htn": "hypertension is a cause and sign of CKD"}),
    DatasetSpec("kidney3", "D14", "kidney", "kidney", "Kidney Stone Prediction (urine analysis)",
                "Kaggle harshghadiya/kidneystone", "target", 90, (45, 45), "1 = kidney stone", prep_kidney3),
    DatasetSpec("skin1", "D15", "skin", "skin", "Skin Cancer MNIST: HAM10000 (metadata)",
                "Kaggle kmader/skin-cancer-mnist-ham10000", "dx", 10015, None,
                "1 = malignant (mel, bcc, akiec), 0 = benign (nv, bkl, df, vasc)", prep_skin1,
                ["Multiclass (7) in the article", "One row per lesion", "`dx_type` dropped: leakage",
                 "Only age, sex and body site: the information is in the images"]),
    DatasetSpec("skin2", "D16", "skin", "skin", "Dermatology", "UCI 33", "class", 366, None,
                "1 = psoriasis, 0 = the 5 other erythemato-squamous diseases", prep_skin2,
                ["Multiclass (6) in the article; all classes are diseases"],
                reviewed={"elongation of the rete ridges": "histopathological hallmark of psoriasis",
                          "spongiosis": "hallmark of eczematous dermatitis, absent in psoriasis"}),
]
SPECS_BY_ID = {s.dataset_id: s for s in SPECS}
SPECS_BY_CODE = {s.code: s for s in SPECS}


def get_spec(key: str) -> DatasetSpec:
    """Accepts a dataset_id (kidney_D13), a code (kidney2) or an article id (D13)."""
    if key in SPECS_BY_ID:
        return SPECS_BY_ID[key]
    if key in SPECS_BY_CODE:
        return SPECS_BY_CODE[key]
    for s in SPECS:
        if s.article_id.lower() == key.lower():
            return s
    raise KeyError(f"unknown dataset {key!r}; valid: {list(SPECS_BY_ID)}")


def load_raw(spec: DatasetSpec) -> pd.DataFrame:
    return read_csv(spec.path)


def load_prepared(spec: DatasetSpec, **kw) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    log: list[str] = []
    X, y = spec.prepare(load_raw(spec), log, **kw)
    assert X.select_dtypes(exclude="number").shape[1] == 0, f"{spec.code}: non-numeric features"
    assert set(y.unique()) <= {0, 1}, f"{spec.code}: target is not 0/1"
    return X, y, log
