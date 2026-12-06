"""Shared preprocessing for the Heart Disease (Cardiovascular Disease) Risk project.

Author: Ritika (data & preprocessing). Used by every model notebook and the Streamlit app.

Every team member imports from here so that cleaning, feature engineering,
splitting and scaling are identical in the notebooks, the model experiments
and the Streamlit app.

    from src.preprocessing import load_splits, build_preprocessor, CV

    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
    pipe = Pipeline([("prep", build_preprocessor(scale=True)),
                     ("model", LogisticRegression(max_iter=1000))])
    cross_val_score(pipe, X_train, y_train, cv=CV, scoring="roc_auc")  # tuning
    pipe.fit(X_train, y_train); pipe.score(X_val, y_val)                # comparison

Split: 70% train / 15% validation / 15% test, stratified on the target.
  train      -> fit models and tune hyperparameters (5-fold CV inside train)
  validation -> compare the tuned models with each other, choose the final one
  test       -> touched ONCE, to report the chosen model

Rule: the scaler is always inside the Pipeline, so it learns from training
data only and never sees validation or test rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "cardio_data_processed.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

TARGET = "cardio"
RANDOM_STATE = 42
TEST_SIZE = 0.15   # share of all rows
VAL_SIZE = 0.15    # share of all rows

# Hyperparameter tuning: 5-fold stratified CV on the training set.
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# --------------------------------------------------------------------------
# Cleaning thresholds (domain plausibility for adults aged 29-65).
# Set before looking at model results, so they are not tuned on the target.
# --------------------------------------------------------------------------
HEIGHT_RANGE = (130, 210)   # cm
WEIGHT_MIN = 35             # kg
BMI_RANGE = (15, 60)        # kg/m^2

# --------------------------------------------------------------------------
# Final model inputs, grouped by type.
# --------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age_years", "height", "weight", "bmi",
    "ap_hi", "ap_lo", "pulse_pressure", "map",
]
ORDINAL_FEATURES = ["cholesterol", "gluc", "bp_stage", "bmi_class", "lifestyle_risk"]
BINARY_FEATURES = ["is_male", "smoke", "alco", "active"]
FEATURES = NUMERIC_FEATURES + ORDINAL_FEATURES + BINARY_FEATURES

BP_STAGE_LABELS = {0: "Normal", 1: "Elevated", 2: "Hypertension Stage 1", 3: "Hypertension Stage 2"}
BMI_CLASS_LABELS = {0: "Underweight", 1: "Normal", 2: "Overweight", 3: "Obese"}


def load_raw(path: str | Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


# --------------------------------------------------------------------------
# Feature engineering. Row-wise formulas only: nothing is learned from the
# data, so applying them before the split cannot leak information.
# --------------------------------------------------------------------------
def bp_stage(ap_hi, ap_lo):
    """ACC/AHA 2017 blood-pressure stage. The higher of the two readings decides."""
    ap_hi = np.asarray(ap_hi)
    ap_lo = np.asarray(ap_lo)
    return np.select(
        [(ap_hi >= 140) | (ap_lo >= 90),
         (ap_hi >= 130) | (ap_lo >= 80),
         ap_hi >= 120],
        [3, 2, 1],
        default=0,
    )


def bmi_class(bmi):
    """WHO BMI classes: <18.5 underweight, <25 normal, <30 overweight, else obese."""
    return np.digitize(np.asarray(bmi, dtype=float), [18.5, 25, 30])


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered columns. Needs: age_years, gender, height, weight, ap_hi,
    ap_lo, cholesterol, gluc, smoke, alco, active. Works on one row too (Streamlit)."""
    out = df.copy()
    out["is_male"] = (out["gender"] == 2).astype(int)          # 1 = female, 2 = male
    out["bmi"] = out["weight"] / (out["height"] / 100) ** 2
    out["pulse_pressure"] = out["ap_hi"] - out["ap_lo"]
    out["map"] = (out["ap_hi"] + 2 * out["ap_lo"]) / 3         # mean arterial pressure
    out["bp_stage"] = bp_stage(out["ap_hi"], out["ap_lo"])
    out["bmi_class"] = bmi_class(out["bmi"])
    out["lifestyle_risk"] = out["smoke"] + out["alco"] + (1 - out["active"])
    return out


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the cleaning steps in order. Returns (clean_df, log) where log
    records how many rows each step removed."""
    log = []
    out = df.copy()

    def record(step, before, reason):
        log.append({"step": step, "rows_removed": before - len(out),
                    "rows_left": len(out), "reason": reason})

    # 1. Drop columns that are identifiers or redundant.
    n = len(out)
    out = out.drop(columns=["id", "bp_category", "bp_category_encoded"])
    record("Drop id, bp_category, bp_category_encoded", n,
           "id is a row label; bp_category_encoded is a copy of bp_category; "
           "bp_category mislabels some rows and is recomputed as bp_stage")

    # 2. Exact duplicates (same values, same label).
    n = len(out)
    out = out.drop_duplicates(keep="first")
    record("Exact duplicate rows", n, "same person entered twice")

    # 3. Same inputs, different label: no way to know which label is right.
    n = len(out)
    feature_cols = [c for c in out.columns if c != TARGET]
    conflict = out.groupby(feature_cols)[TARGET].transform("nunique") > 1
    out = out[~conflict]
    record("Duplicates with conflicting labels", n, "identical inputs, contradicting target")

    # 4. Systolic must be higher than diastolic.
    n = len(out)
    out = out[out["ap_hi"] > out["ap_lo"]]
    record("ap_hi <= ap_lo", n, "systolic below or equal to diastolic is physically invalid")

    # 5. Height outside plausible adult range.
    n = len(out)
    out = out[out["height"].between(*HEIGHT_RANGE)]
    record(f"Height outside {HEIGHT_RANGE[0]}-{HEIGHT_RANGE[1]} cm", n, "data-entry errors (e.g. 55 cm, 250 cm)")

    # 6. Weight too low for an adult.
    n = len(out)
    out = out[out["weight"] >= WEIGHT_MIN]
    record(f"Weight below {WEIGHT_MIN} kg", n, "data-entry errors (e.g. 11 kg)")

    # 7. BMI recomputed from the cleaned height/weight, then range-checked.
    n = len(out)
    bmi = out["weight"] / (out["height"] / 100) ** 2
    out = out[bmi.between(*BMI_RANGE)]
    record(f"BMI outside {BMI_RANGE[0]}-{BMI_RANGE[1]}", n, "impossible height/weight combination")

    # 8. Age: precise years from days (age_years in the file is truncated).
    out["age_years"] = (out["age"] / 365.25).round(2)
    out = out.drop(columns=["age"])

    out = out.reset_index(drop=True)
    log_df = pd.DataFrame(log)
    if verbose:
        print(log_df.to_string(index=False))
        print(f"\nTotal removed: {len(df) - len(out)} of {len(df)} "
              f"({(len(df) - len(out)) / len(df):.2%}); final rows: {len(out)}")
    return out, log_df


# --------------------------------------------------------------------------
# Split and scale
# --------------------------------------------------------------------------
def split(df: pd.DataFrame):
    """70/15/15 stratified split. Returns X_train, X_val, X_test, y_train, y_val, y_test."""
    X = df[FEATURES]
    y = df[TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y_rest,
        random_state=RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    """Unfitted column transformer.

    scale=True  -> StandardScaler on numeric and ordinal columns, binaries kept as 0/1.
                   Use for Logistic Regression, KNN, SVM, neural network, K-Means, GMM.
    scale=False -> everything passed through. Use for Decision Tree, Random Forest,
                   Gradient Boosting, XGBoost and Naive Bayes (tree splits do not
                   depend on feature scale).
    """
    scaled_cols = NUMERIC_FEATURES + ORDINAL_FEATURES
    if scale:
        transformers = [("scale", StandardScaler(), scaled_cols),
                        ("binary", "passthrough", BINARY_FEATURES)]
    else:
        transformers = [("keep", "passthrough", scaled_cols + BINARY_FEATURES)]
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def prepare_input(raw: pd.DataFrame) -> pd.DataFrame:
    """For the Streamlit app: raw user inputs -> model feature frame."""
    return engineer_features(raw)[FEATURES]


# --------------------------------------------------------------------------
# Raw inputs for the Streamlit app: what the user types in, with the ranges
# the model was trained on. Predictions outside these ranges are not reliable.
# --------------------------------------------------------------------------
RAW_INPUT_SPEC = {
    # field:       (label,                         min,  max,  default, kind)
    "age_years":   ("Age (years)",                  30,   65,   50,     "number"),
    "gender":      ("Gender (1 = female, 2 = male)", 1,    2,    1,      "choice"),
    "height":      ("Height (cm)",                  130,  210,  165,    "number"),
    "weight":      ("Weight (kg)",                  35,   200,  70,     "number"),
    "ap_hi":       ("Systolic BP (mmHg)",           90,   180,  120,    "number"),
    "ap_lo":       ("Diastolic BP (mmHg)",          60,   120,  80,     "number"),
    "cholesterol": ("Cholesterol (1 normal, 2 above, 3 well above)", 1, 3, 1, "choice"),
    "gluc":        ("Glucose (1 normal, 2 above, 3 well above)",     1, 3, 1, "choice"),
    "smoke":       ("Smokes (0 no, 1 yes)",          0,    1,    0,      "choice"),
    "alco":        ("Drinks alcohol (0 no, 1 yes)",  0,    1,    0,      "choice"),
    "active":      ("Physically active (0 no, 1 yes)", 0,  1,    1,      "choice"),
}
RAW_INPUT_FIELDS = list(RAW_INPUT_SPEC)


def validate_input(raw: dict) -> list[str]:
    """Return a list of problems with one raw input record (empty list = OK)."""
    problems = []
    for field, (label, lo, hi, _, _) in RAW_INPUT_SPEC.items():
        if field not in raw:
            problems.append(f"Missing: {label}")
        elif not lo <= raw[field] <= hi:
            problems.append(f"{label} must be between {lo} and {hi} (model was trained on this range)")
    if not problems:
        if raw["ap_hi"] <= raw["ap_lo"]:
            problems.append("Systolic BP must be higher than diastolic BP")
        bmi = raw["weight"] / (raw["height"] / 100) ** 2
        if not BMI_RANGE[0] <= bmi <= BMI_RANGE[1]:
            problems.append(f"Height and weight give BMI {bmi:.1f}, outside {BMI_RANGE[0]}-{BMI_RANGE[1]}")
    return problems


SPLIT_NAMES = ("train", "validation", "test")


def run_pipeline(path: str | Path = RAW_PATH, save: bool = True, verbose: bool = True):
    """Load -> clean -> engineer -> split -> (optionally) save every dataset.

    Files written to data/processed/:
      cardio_cleaned.csv          cleaned rows, original columns (before feature engineering)
      cardio_processed_full.csv   cleaned + engineered features + target + `split` column
      train.csv / validation.csv / test.csv            unscaled (17 features + target)
      scaled/train_scaled.csv, ...                     StandardScaler fitted on train only
    """
    cleaned, _ = clean(load_raw(path), verbose=verbose)
    df = engineer_features(cleaned)
    X_train, X_val, X_test, y_train, y_val, y_test = split(df)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "scaled").mkdir(exist_ok=True)
        cleaned.to_csv(PROCESSED_DIR / "cardio_cleaned.csv", index=False)

        full = df[FEATURES + [TARGET]].copy()
        for name, X in zip(SPLIT_NAMES, (X_train, X_val, X_test)):
            full.loc[X.index, "split"] = name
        full.to_csv(PROCESSED_DIR / "cardio_processed_full.csv", index=False)

        scaler = build_preprocessor(scale=True).fit(X_train)       # train only
        for name, X, y in zip(SPLIT_NAMES, (X_train, X_val, X_test), (y_train, y_val, y_test)):
            X.assign(**{TARGET: y}).to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
            Xs = pd.DataFrame(scaler.transform(X), columns=scaler.get_feature_names_out(), index=X.index)
            Xs[FEATURES].round(6).assign(**{TARGET: y}).to_csv(
                PROCESSED_DIR / "scaled" / f"{name}_scaled.csv", index=False)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_splits(scaled: bool = False):
    """Read the saved split: X_train, X_val, X_test, y_train, y_val, y_test.

    Use scaled=False (default) with a Pipeline. scaled=True gives pre-scaled
    data for quick tries only, since CV on it is not fully leakage-free."""
    out_X, out_y = [], []
    for name in SPLIT_NAMES:
        f = (PROCESSED_DIR / "scaled" / f"{name}_scaled.csv") if scaled else (PROCESSED_DIR / f"{name}.csv")
        d = pd.read_csv(f)
        out_X.append(d[FEATURES]); out_y.append(d[TARGET])
    return (*out_X, *out_y)


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = run_pipeline()
    total = len(X_train) + len(X_val) + len(X_test)
    for name, X, y in zip(SPLIT_NAMES, (X_train, X_val, X_test), (y_train, y_val, y_test)):
        print(f"{name:<11} {len(X):>6,} rows ({len(X) / total:.0%})  CVD share {y.mean():.3f}")
