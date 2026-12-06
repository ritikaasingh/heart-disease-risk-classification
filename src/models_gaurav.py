"""Gaurav's final model configurations: Decision Tree, Random Forest,
Gradient Boosting and XGBoost.

HOW TO UPDATE: after tuning in notebooks/04_models_trees.ipynb,
copy search.best_params_ into the matching pipeline below (unfitted).
Keep the slugs exactly as they are (see src/registry.py MODEL_NAMES).
Status: DEFAULT settings, not tuned yet.

Keep max_depth / n_estimators sensible: the final model file must stay under
50 MB to be committed to GitHub.
"""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import RANDOM_STATE, build_preprocessor


def best_models() -> dict:
    return {
        "decision_tree": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("model", DecisionTreeClassifier(max_depth=8, min_samples_leaf=50,
                                             random_state=RANDOM_STATE)),
        ]),
        "random_forest": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=12,
                                             min_samples_leaf=10, n_jobs=-1,
                                             random_state=RANDOM_STATE)),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("model", GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                 max_depth=4, random_state=RANDOM_STATE)),
        ]),
        "xgboost": Pipeline([
            ("prep", build_preprocessor(scale=False)),
            ("model", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                    subsample=0.8, colsample_bytree=0.8,
                                    eval_metric="logloss", n_jobs=-1,
                                    random_state=RANDOM_STATE)),
        ]),
    }
