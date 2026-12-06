"""Ritika's final model configurations: Logistic Regression and Naive Bayes.

HOW TO UPDATE: after tuning in notebooks/02_models_logreg_naive_bayes.ipynb,
copy search.best_params_ into the matching pipeline below (unfitted).
Keep the slugs exactly as they are (see src/registry.py MODEL_NAMES).
Status: DEFAULT settings, not tuned yet.

scikit-learn 1.9: choose L1 / L2 with l1_ratio (0 = L2, 1 = L1), not penalty=.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src.preprocessing import RANDOM_STATE, build_preprocessor


def best_models() -> dict:
    return {
        "logreg": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", LogisticRegression(C=1.0, l1_ratio=0, solver="saga",
                                         max_iter=5000, random_state=RANDOM_STATE)),
        ]),
        "naive_bayes": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("model", GaussianNB(var_smoothing=1e-9)),
        ]),
    }
