"""Shivam's final model configurations: KNN, SVM and Neural Network (MLP).

HOW TO UPDATE: after tuning in notebooks/03_models_knn_svm_nn.ipynb,
copy search.best_params_ into the matching pipeline below (unfitted).
Keep the slugs exactly as they are (see src/registry.py MODEL_NAMES).
Status: DEFAULT settings, not tuned yet.

Note: the "svm" entry is whichever SVM (linear or RBF) scored best.
It must support predict_proba. scikit-learn 1.9 deprecates SVC(probability=True),
so wrap the SVC in CalibratedClassifierCV(..., ensemble=False) as below.
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocessing import RANDOM_STATE, build_preprocessor


def best_models() -> dict:
    return {
        "knn": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", KNeighborsClassifier(n_neighbors=51, weights="uniform")),
        ]),
        "svm": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE),
                ensemble=False)),
        ]),
        "mlp": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3,
                                    early_stopping=True, max_iter=300,
                                    random_state=RANDOM_STATE)),
        ]),
    }
