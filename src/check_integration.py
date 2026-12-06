"""Integration check. Run before every pull request and after every merge:

    python -m src.check_integration

It checks that the shared pieces still fit together:
  1. the processed data files exist and have the expected shape
  2. every member's best_models() builds, fits on a small sample and predicts
  3. results files use the standard model names and columns
  4. if a final model exists, the Streamlit path works (raw input -> prediction)
Exit code 0 = all good.
"""

from __future__ import annotations

import sys
import traceback

import numpy as np
import pandas as pd

from src import preprocessing as pp
from src.evaluation import RESULTS_DIR
from src.registry import (FINAL_META_PATH, FINAL_MODEL_PATH, MODEL_NAMES, OWNERS,
                          load_final_model, predict_risk)

failures, warnings = [], []


def check(name, fn):
    try:
        msg = fn()
        print(f"  PASS  {name}" + (f": {msg}" if msg else ""))
    except Exception as e:                                   # noqa: BLE001
        failures.append(name)
        print(f"  FAIL  {name}: {e}")
        traceback.print_exc(limit=1)


def data_files():
    X_train, X_val, X_test, y_train, y_val, y_test = pp.load_splits()
    assert list(X_train.columns) == pp.FEATURES, "feature columns changed"
    sizes = (len(X_train), len(X_val), len(X_test))
    assert sizes == (47603, 10201, 10201), f"split sizes changed: {sizes}"
    return f"train/val/test = {sizes}"


def member_models(owner):
    module = __import__(f"src.models_{owner}", fromlist=["best_models"])
    models = module.best_models()
    expected = set(OWNERS[owner])
    assert set(models) == expected, f"slugs {sorted(models)} != expected {sorted(expected)}"
    X_train, X_val, _, y_train, y_val, _ = pp.load_splits()
    Xs, ys = X_train.sample(3000, random_state=0), y_train.sample(3000, random_state=0)
    for slug, pipe in models.items():
        assert not hasattr(pipe, "classes_"), f"{slug}: must be UNFITTED in best_models()"
        pipe.fit(Xs, ys)
        proba = pipe.predict_proba(X_val.head(200))
        assert proba.shape == (200, 2) and np.isfinite(proba).all(), f"{slug}: bad predict_proba"
    return ", ".join(sorted(models))


def results_files():
    files = sorted(RESULTS_DIR.glob("*.csv"))
    if not files:
        return "no results recorded yet"
    names = set(MODEL_NAMES.values())
    for f in files:
        d = pd.read_csv(f)
        for col in ("model", "owner", "val_roc_auc", "val_recall", "val_specificity"):
            assert col in d.columns, f"{f.name}: missing column {col}"
        for m in d["model"]:
            if not any(str(m).startswith(n) for n in names):
                warnings.append(f"{f.name}: model name '{m}' does not start with a standard name {sorted(names)}")
    return f"{len(files)} file(s): " + ", ".join(f.name for f in files)


def final_model():
    if not FINAL_MODEL_PATH.exists():
        return "no final model yet (created in notebooks/06_final_evaluation.ipynb)"
    assert FINAL_META_PATH.exists(), "final_model_meta.json missing"
    pipe, meta = load_final_model()
    assert meta["features"] == pp.FEATURES, "final model was trained on different features"
    example = {f: spec[3] for f, spec in pp.RAW_INPUT_SPEC.items()}
    assert pp.validate_input(example) == [], "default app input fails validation"
    out = predict_risk(example, pipe, meta)
    assert 0 <= out["probability"] <= 1
    return f"{meta['model_name']} (threshold {meta['threshold']:.2f}); example input -> p = {out['probability']:.3f}"


if __name__ == "__main__":
    print("Integration check")
    check("1. processed data files", data_files)
    for owner in OWNERS:
        check(f"2. models_{owner}.best_models()", lambda o=owner: member_models(o))
    check("3. results files", results_files)
    check("4. final model + app prediction path", final_model)
    for w in warnings:
        print(f"  WARN  {w}")
    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    sys.exit(1 if failures else 0)
