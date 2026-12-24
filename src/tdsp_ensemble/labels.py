"""Plain names of the variables and outcomes, for the site and the explanation tables."""
from __future__ import annotations

OUTCOMES = {  # code -> (positive class, negative class)
    "heart1": ("heart disease", "no heart disease"), "heart2": ("heart disease", "no heart disease"),
    "heart3": ("heart disease", "no heart disease"), "heart4": ("died during follow-up", "survived the follow-up"),
    "liver1": ("group 1 of the BUPA file", "group 2 of the BUPA file"), "liver2": ("liver patient", "not a liver patient"),
    "liver3": ("hepatocellular carcinoma", "cholangiocarcinoma"),
    "diabetes1": ("diabetes", "no diabetes"), "diabetes2": ("diabetes", "no diabetes"), "diabetes3": ("diabetes", "no diabetes"),
    "diabetes4": ("signs of retinopathy", "no signs of retinopathy"),
    "kidney1": ("chronic kidney disease", "no kidney disease"), "kidney2": ("chronic kidney disease", "no kidney disease"),
    "kidney3": ("kidney stone", "no kidney stone"),
    "skin1": ("malignant lesion", "benign lesion"), "skin2": ("psoriasis", "another skin disease"),
}
COMMON = {
    "age": "Age", "sex": "Sex", "gender": "Sex", "sex_male": "Sex", "cp": "Chest pain type", "restecg": "Resting ECG",
    "trestbps": "Resting blood pressure", "resting bp s": "Resting blood pressure", "chol": "Cholesterol", "cholesterol": "Cholesterol",
    "fbs": "High fasting blood sugar", "fasting blood sugar": "High fasting blood sugar", "thalach": "Maximum heart rate",
    "max heart rate": "Maximum heart rate", "exang": "Chest pain on exercise", "exercise angina": "Chest pain on exercise",
    "oldpeak": "ST depression", "slope": "ST slope", "st slope": "ST slope", "ca": "Narrowed vessels (0-3)", "thal": "Thallium scan",
    **{f"ma{i}": f"Microaneurysms (level {i})" for i in range(1, 7)}, **{f"exudate{i}": f"Exudates (level {i})" for i in range(1, 9)},
    "exudate3.1": "Exudates (level 4)",
    "pnl infiltrate": "PNL infiltrate", "knee elbow involvement": "Knee and elbow involvement",
    "time": "Follow-up time (days)",
    "anaemia": "Anaemia", "creatinine_phosphokinase": "CPK enzyme", "diabetes": "Diabetes", "ejection_fraction": "Ejection fraction (%)",
    "high_blood_pressure": "High blood pressure", "platelets": "Platelets", "serum_creatinine": "Creatinine", "serum_sodium": "Sodium",
    "smoking": "Smoking", "mcv": "Red cell volume (MCV)", "alkphos": "Alkaline phosphatase", "sgpt": "ALT enzyme (SGPT)",
    "sgot": "AST enzyme (SGOT)", "gammagt": "Gamma-GT enzyme", "drinks": "Drinks per day", "tb": "Total bilirubin", "db": "Direct bilirubin",
    "tp": "Total protein", "alb": "Albumin", "a/g ratio": "Albumin / globulin", "year": "During the pandemic", "month": "Month",
    "size": "Tumour size", "ps": "Performance status (0-4)", "presentation": "How it was found",
    "bloodpressure": "Blood pressure", "skinthickness": "Skin fold thickness", "bmi": "BMI", "pedigree": "Family history score",
    "highbp": "High blood pressure", "physicallyactive": "Physical activity (0-3)", "soundsleep": "Sound sleep (hours)", "sleep": "Sleep (hours)",
    "regularmedicine": "Takes regular medicine", "junkfood": "Junk food (0-3)", "stress": "Stress (0-3)", "bplevel": "Blood pressure level (0-2)",
    "pregancies": "Pregnancies", "pdiabetes": "Gestational diabetes", "uriationfreq": "Frequent urination", "family_diabetes": "Diabetes in the family",
    "macula_opticdisc_distance": "Macula to optic disc distance", "opticdisc_diameter": "Optic disc diameter", "am_fm_classification": "AM/FM result",
    "quality": "Image quality ok", "pre_screening": "Pre-screening positive",
    "bp": "Blood pressure", "sg": "Urine specific gravity", "al": "Albumin in urine", "su": "Sugar in urine", "rbc": "Red blood cells", "pc": "Pus cells",
    "pcc": "Pus cell clumps", "ba": "Bacteria", "bgr": "Blood glucose", "bu": "Blood urea", "sc": "Creatinine", "sod": "Sodium", "pot": "Potassium",
    "hemo": "Haemoglobin", "pcv": "Packed cell volume", "wc": "White cell count", "rc": "Red cell count", "wbcc": "White cell count",
    "rbcc": "Red cell count", "htn": "Hypertension", "dm": "Diabetes", "cad": "Coronary artery disease", "appet": "Appetite", "pe": "Swollen feet",
    "ane": "Anaemia", "gravity": "Urine specific gravity", "ph": "Urine pH", "osmo": "Osmolarity", "cond": "Conductivity", "urea": "Urea",
    "calc": "Calcium", "loc": "Body site",
}
SEX = ["female", "male"]
UCI_CP = {"1": "typical angina", "2": "atypical angina", "3": "other pain", "4": "no pain"}
UCI_ECG = {"0": "normal", "1": "ST-T abnormality", "2": "thick heart muscle"}
OPTIONS = {  # names of the categories, only where the source documents them
    ("heart1", "cp"): UCI_CP, ("heart2", "cp"): UCI_CP, ("heart1", "restecg"): UCI_ECG, ("heart2", "restecg"): UCI_ECG,
    ("heart2", "thal"): {"3.0": "normal", "6.0": "fixed defect", "7.0": "reversible defect"},
}
BINARY = {("kidney1", "rbc"): ["abnormal", "normal"], ("kidney1", "pc"): ["abnormal", "normal"], ("kidney1", "appet"): ["poor", "good"],
          ("kidney2", "Rbc"): ["0", "1"]}


def label(name: str) -> str:
    return COMMON.get(name.lower(), name.replace("_", " ").replace("-", " ").strip().capitalize())


def decorate(code: str, feats: list[dict]) -> list[dict]:
    """Adds the display names to the output of ``decision.describe_features``."""
    out = []
    for f in feats:
        f = {**f, "label": label(f["name"])}
        if f["kind"] == "category":
            names = OPTIONS.get((code, f["name"]), {})
            f["option_labels"] = [names.get(o, f"type {o.removesuffix('.0')}" if o.replace(".", "").isdigit() else o) for o in f["options"]]
        elif f["kind"] == "binary":
            f["option_labels"] = SEX if f["label"] == "Sex" else BINARY.get((code, f["name"]), ["no", "yes"])
        out.append(f)
    return out
