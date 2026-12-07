"""Shivam's tuned model configurations: KNN, SVM and Neural Network (MLP).

Hyperparameters selected using five-fold stratified cross-validation
on the training data in notebooks/03_models_knn_svm_nn.ipynb.

All pipelines are returned unfitted and use the shared preprocessing.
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
            ("model", KNeighborsClassifier(
                n_neighbors=71,
                p=2,
                weights="uniform"
            )),
        ]),

        "svm": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", CalibratedClassifierCV(
                estimator=SVC(
                    kernel="linear",
                    C=1.0,
                    random_state=RANDOM_STATE
                ),
                method="sigmoid",
                cv=3,
                ensemble=False
            )),
        ]),

        "mlp": Pipeline([
            ("prep", build_preprocessor(scale=True)),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64,),
                alpha=0.001,
                learning_rate_init=0.0005,
                activation="relu",
                solver="adam",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
                max_iter=300,
                random_state=RANDOM_STATE
            )),
        ]),
    }
