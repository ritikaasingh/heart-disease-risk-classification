"""Shared evaluation helper so every model lands in ONE comparison table.

    from src.evaluation import record_result
    search.fit(X_train, y_train)
    record_result("Random Forest", "Gaurav", search, X_val, y_val)

Each call appends (or replaces) one row in reports/results/<owner>.csv.
One file per person, so results never cause git merge conflicts.
load_results() combines all of them into the team comparison table.

Each row holds:
  - the 5-fold CV ROC-AUC from the search (mean ± std), if a search object is given
  - validation-set metrics: ROC-AUC, PR-AUC, accuracy, precision, recall,
    specificity, F1 and the confusion-matrix counts
The test set is never touched here.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "reports" / "results"


def validation_metrics(model, X_val, y_val, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X_val)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
    return {
        "val_roc_auc": roc_auc_score(y_val, proba),
        "val_pr_auc": average_precision_score(y_val, proba),
        "val_accuracy": accuracy_score(y_val, pred),
        "val_precision": precision_score(y_val, pred),
        "val_recall": recall_score(y_val, pred),
        "val_specificity": tn / (tn + fp),
        "val_f1": f1_score(y_val, pred),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def record_result(model_name: str, owner: str, fitted, X_val, y_val,
                  threshold: float = 0.5, notes: str = "") -> pd.DataFrame:
    """fitted: a fitted GridSearchCV/RandomizedSearchCV (CV scores are read from it)
    or any fitted estimator/pipeline with predict_proba."""
    row = {"model": model_name, "owner": owner, "threshold": threshold}
    if hasattr(fitted, "cv_results_"):
        i = fitted.best_index_
        row["best_params"] = str(fitted.best_params_)
        row["cv_roc_auc_mean"] = fitted.cv_results_["mean_test_score"][i]
        row["cv_roc_auc_std"] = fitted.cv_results_["std_test_score"][i]
        estimator = fitted.best_estimator_
    else:
        row["best_params"] = str(getattr(fitted, "get_params", lambda: {})())[:300]
        estimator = fitted
    t = time.perf_counter()
    row.update(validation_metrics(estimator, X_val, y_val, threshold))
    row["predict_time_s"] = time.perf_counter() - t
    row["notes"] = notes

    path = RESULTS_DIR / f"{owner.strip().lower().replace(' ', '_')}.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not table.empty:
        table = table[table["model"] != model_name]          # re-running replaces the old row
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    num = table.select_dtypes(include=[np.number]).columns
    table[num] = table[num].round(4)
    table.to_csv(path, index=False)
    return table.sort_values("val_roc_auc", ascending=False)


def load_results(save: bool = True) -> pd.DataFrame:
    """The consolidated comparison table: every member's results, best first.
    Also written to reports/model_comparison.csv for the report."""
    files = sorted(RESULTS_DIR.glob("*.csv"))
    if not files:
        print("No results yet. Call record_result(...) after fitting a model.")
        return pd.DataFrame()
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    table = table.sort_values("val_roc_auc", ascending=False).reset_index(drop=True)
    if save:
        table.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    return table
