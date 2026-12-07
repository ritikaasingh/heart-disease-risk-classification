"""Ritika's final model configurations: Logistic Regression and Naive Bayes.

Tuned in notebooks/02_models_logreg_naive_bayes.ipynb (5-fold stratified CV on
train, scoring ROC-AUC); section 4 of that notebook explains the improvements.
Keep the slugs exactly as they are (see src/registry.py MODEL_NAMES).
Status: TUNED (improved, section 4).

  logreg       Degree-2 logistic regression: the 17 scaled features plus their squares and
               pairwise products (170 terms), standardised again, L1 (l1_ratio=1), C=0.03, saga.
               L1 keeps 72 of the 170 terms.
               CV ROC-AUC 0.8001, validation ROC-AUC 0.7887.
               (Linear L1, C=0.1, from section 1: CV 0.7922, validation 0.7822.)
  naive_bayes  CategoricalNB on the 10 non-redundant features; age, BMI, ap_hi and ap_lo are cut
               into 20 quantile bins (edges fitted on the training data), alpha=1.
               CV ROC-AUC 0.7893, validation ROC-AUC 0.7804.
               (GaussianNB, var_smoothing=1e-3, from section 2: CV 0.7865, validation 0.7766.)

scikit-learn 1.9: choose L1 / L2 with l1_ratio (0 = L2, 1 = L1), not penalty=.
"""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, PolynomialFeatures, StandardScaler

from src.preprocessing import RANDOM_STATE, build_preprocessor

# Naive Bayes assumes independent features, so the derived copies are left out:
# height/weight -> bmi, pulse_pressure/map -> ap_hi/ap_lo, bp_stage/bmi_class/lifestyle_risk.
NB_FEATURES = ["age_years", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc",
               "is_male", "smoke", "alco", "active"]
NB_BINNED = ["age_years", "bmi", "ap_hi", "ap_lo"]                       # cut into quantile bins
NB_CATS = [f for f in NB_FEATURES if f not in NB_BINNED]                  # already categories


def best_models() -> dict:
    return {
        "logreg": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=0.03, l1_ratio=1, solver="saga",
                                         max_iter=5000, random_state=RANDOM_STATE)),
        ]),
        "naive_bayes": Pipeline([
            ("prep", ColumnTransformer([
                ("bins", KBinsDiscretizer(n_bins=20, encode="ordinal", strategy="quantile",
                                          quantile_method="averaged_inverted_cdf"), NB_BINNED),
                ("cats", "passthrough", NB_CATS),
            ])),
            ("model", CategoricalNB(alpha=1.0)),
        ]),
    }
