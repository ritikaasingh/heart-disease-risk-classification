
"""Shivam's tuned models: KNN, SVM, MLP and Stacking Ensemble.

Individual model hyperparameters were selected using stratified
five-fold cross-validation.

The stacking ensemble uses:
- KNN, SVM and MLP as base estimators.
- Five-fold out-of-fold predictions for meta-model training.
- Logistic Regression as the meta-classifier.
- Five fold-trained instances of each base estimator for prediction.

All models use the shared preprocessing pipeline.
"""

import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import RANDOM_STATE, build_preprocessor


def best_models() -> dict:
    """Return the three tuned individual models, unfitted."""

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


class StackingEnsemble(ClassifierMixin, BaseEstimator):
    """Cross-fitted stacking ensemble with fold-averaged base predictions."""

    def __init__(
        self,
        estimators=None,
        n_splits=5,
        random_state=RANDOM_STATE,
        meta_C=1.0
    ):
        self.estimators = estimators
        self.n_splits = n_splits
        self.random_state = random_state
        self.meta_C = meta_C

    @staticmethod
    def _take_rows(data, indices):
        """Select rows from pandas or NumPy data."""
        if hasattr(data, "iloc"):
            return data.iloc[indices]
        return np.asarray(data)[indices]

    def fit(self, X, y):
        """Train base models using OOF predictions and fit meta-model."""

        y_array = np.asarray(y)

        if len(np.unique(y_array)) != 2 or not np.array_equal(
            np.unique(y_array), np.array([0, 1])
        ):
            raise ValueError("StackingEnsemble requires binary labels 0 and 1.")

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        base_estimators = (
            best_models() if self.estimators is None
            else self.estimators
        )

        model_names = ["knn", "svm", "mlp"]

        if list(base_estimators.keys()) != model_names:
            raise ValueError(
                "Base estimators must be ordered as: knn, svm, mlp."
            )

        self.model_names_ = model_names

        cv = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        # Generate out-of-fold predictions for meta-model training.
        oof_features = np.zeros((len(y_array), len(model_names)))

        # Retain every fold-trained base model for future prediction.
        self.fold_models_ = {
            name: [] for name in model_names
        }

        for train_idx, valid_idx in cv.split(X, y_array):

            X_fold_train = self._take_rows(X, train_idx)
            X_fold_valid = self._take_rows(X, valid_idx)

            y_fold_train = y_array[train_idx]

            for model_idx, name in enumerate(model_names):

                model = clone(base_estimators[name])

                model.fit(X_fold_train, y_fold_train)

                # OOF prediction for held-out training samples.
                oof_features[valid_idx, model_idx] = (
                    model.predict_proba(X_fold_valid)[:, 1]
                )

                self.fold_models_[name].append(model)

        # Train Logistic Regression on the OOF predictions.
        self.meta_model_ = LogisticRegression(
            C=self.meta_C,
            max_iter=1000,
            random_state=self.random_state
        )

        self.meta_model_.fit(oof_features, y_array)

        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True

        return self

    def predict_proba(self, X):
        """Average fold-model probabilities and apply meta-classifier."""

        check_is_fitted(self, "meta_model_")

        # Each column represents one base model's averaged probability.
        meta_features = np.zeros((X.shape[0], len(self.model_names_)))

        for model_idx, name in enumerate(self.model_names_):

            fold_probabilities = []

            for model in self.fold_models_[name]:
                fold_probabilities.append(
                    model.predict_proba(X)[:, 1]
                )

            meta_features[:, model_idx] = np.mean(
                fold_probabilities, axis=0
            )

        return self.meta_model_.predict_proba(meta_features)

    def predict(self, X):
        """Return binary predictions using threshold 0.50."""

        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= 0.50).astype(int)


def best_ensemble() -> StackingEnsemble:
    """Return the finalized stacking ensemble, unfitted."""

    return StackingEnsemble(
        estimators=best_models(),
        n_splits=5,
        random_state=RANDOM_STATE,
        meta_C=1.0
    )
