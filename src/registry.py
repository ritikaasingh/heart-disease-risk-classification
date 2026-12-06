"""Model registry: the single place where the three members' work meets.

    - Every member lists their TUNED (unfitted) pipelines in their own file:
        src/models_ritika.py, src/models_shivam.py, src/models_gaurav.py
      each with a function  best_models() -> {slug: Pipeline}.
    - Shivam's final-evaluation notebook picks the winner with candidate_models(),
      refits it, tests it once, and calls save_final_model(...).
    - Gaurav's Streamlit app only calls load_final_model() and predict_risk(...).

Model slugs (file names) and display names (used in record_result and the report)
must come from MODEL_NAMES below, so the comparison table and the app agree.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import FEATURES, prepare_input

ROOT = Path(__file__).resolve().parents[1]
FINAL_MODEL_PATH = ROOT / "models" / "final_model.joblib"
FINAL_META_PATH = ROOT / "models" / "final_model_meta.json"

# slug -> display name, grouped by owner
MODEL_NAMES = {
    # Ritika
    "logreg": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    # Shivam
    "knn": "KNN",
    "svm": "SVM",
    "mlp": "Neural Network (MLP)",
    # Gaurav
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
}
OWNERS = {"ritika": ["logreg", "naive_bayes"],
          "shivam": ["knn", "svm", "mlp"],
          "gaurav": ["decision_tree", "random_forest", "gradient_boosting", "xgboost"]}


def candidate_models() -> dict:
    """All members' tuned pipelines, unfitted: {slug: Pipeline}."""
    from src import models_gaurav, models_ritika, models_shivam
    out = {}
    for module in (models_ritika, models_shivam, models_gaurav):
        out.update(module.best_models())
    return out


def save_final_model(pipeline, slug: str, threshold: float, val_metrics: dict,
                     test_metrics: dict, trained_on: str, notes: str = "") -> None:
    """Called once, by Shivam, in notebooks/06_final_evaluation.ipynb."""
    assert slug in MODEL_NAMES, f"unknown slug {slug!r}; use one of {list(MODEL_NAMES)}"
    FINAL_MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, FINAL_MODEL_PATH, compress=3)
    meta = {
        "slug": slug,
        "model_name": MODEL_NAMES[slug],
        "threshold": float(threshold),
        "features": FEATURES,
        "trained_on": trained_on,
        "validation_metrics": {k: float(v) for k, v in val_metrics.items()},
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "saved": date.today().isoformat(),
        "notes": notes,
    }
    FINAL_META_PATH.write_text(json.dumps(meta, indent=2))
    size_mb = FINAL_MODEL_PATH.stat().st_size / 1e6
    print(f"Saved {FINAL_MODEL_PATH.name} ({size_mb:.1f} MB) and {FINAL_META_PATH.name}")
    if size_mb > 50:
        print("WARNING: over 50 MB. GitHub rejects files over 100 MB. "
              "Limit tree depth / number of trees and save again.")


def load_final_model():
    """Returns (pipeline, meta dict). Used by the Streamlit app."""
    return joblib.load(FINAL_MODEL_PATH), json.loads(FINAL_META_PATH.read_text())


def predict_risk(raw: dict, pipeline=None, meta=None) -> dict:
    """One raw input record (see preprocessing.RAW_INPUT_SPEC) -> prediction."""
    if pipeline is None:
        pipeline, meta = load_final_model()
    X = prepare_input(pd.DataFrame([raw]))
    p = float(pipeline.predict_proba(X)[0, 1])
    return {"probability": p, "threshold": meta["threshold"],
            "prediction": int(p >= meta["threshold"]),
            "label": "Higher risk of CVD" if p >= meta["threshold"] else "Lower risk of CVD"}
