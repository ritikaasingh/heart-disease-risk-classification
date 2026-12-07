"""Ritika's final model configurations: Logistic Regression and Naive Bayes.

Tuned in notebooks/02_models_logreg_naive_bayes.ipynb (5-fold stratified CV on
train, scoring ROC-AUC). Keep the slugs exactly as they are (see src/registry.py MODEL_NAMES).
Status: TUNED.

  logreg       L1 (l1_ratio=1), C=0.1, saga.  CV ROC-AUC 0.7922, validation ROC-AUC 0.7822.
               L2 with C=0.1 scores the same; L1 is kept because it sets 4 redundant
               features to zero (ap_lo, pulse_pressure, bmi, smoke), so it is simpler to explain.
  naive_bayes  GaussianNB on the 10 non-redundant features, var_smoothing=1e-3.
               CV ROC-AUC 0.7865, validation ROC-AUC 0.7766 (all 17 features: 0.7805 / 0.7700).

scikit-learn 1.9: choose L1 / L2 with l1_ratio (0 = L2, 1 = L1), not penalty=.
"""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src.preprocessing import RANDOM_STATE, build_preprocessor

# Naive Bayes assumes independent features, so the derived copies are left out:
# height/weight -> bmi, pulse_pressure/map -> ap_hi/ap_lo, bp_stage/bmi_class/lifestyle_risk.
NB_FEATURES = ["age_years", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc",
               "is_male", "smoke", "alco", "active"]


def best_models() -> dict:
    return {
        "logreg": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", LogisticRegression(C=0.1, l1_ratio=1, solver="saga",
                                         max_iter=5000, random_state=RANDOM_STATE)),
        ]),
        "naive_bayes": Pipeline([
            ("prep", ColumnTransformer([("keep", "passthrough", NB_FEATURES)])),
            ("model", GaussianNB(var_smoothing=1e-3)),
        ]),
    }
