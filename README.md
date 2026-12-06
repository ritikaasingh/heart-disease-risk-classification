# Heart Disease (Cardiovascular Disease) Risk Classification

AIT511 Machine Learning: Course Project II, problem 3.6. **Team:** Ritika, Shivam, Gaurav.
An educational project. **Not a medical diagnostic tool.**

- [PROJECT_BRIEF.md](PROJECT_BRIEF.md): problem statement, requirements, who does what, collaboration setup, timeline
- [PREPROCESSING_SUMMARY.md](PREPROCESSING_SUMMARY.md): what was done to the data and why
- [docs/Team_Handbook_Code_Distribution.pdf](docs/Team_Handbook_Code_Distribution.pdf): **who codes what and how the pieces fit together (read this first)**

## Project layout

```
data/
  raw/cardio_data_processed.csv            original dataset (68,205 rows)
  processed/
    cardio_cleaned.csv                     after cleaning (68,005 rows)
    cardio_processed_full.csv              cleaned + engineered features + split column
    train.csv / validation.csv / test.csv  70 / 15 / 15 split (47,603 / 10,201 / 10,201)
    scaled/*_scaled.csv                    standard-scaled copies (scaler fitted on train)
src/
  preprocessing.py                         cleaning, features, split, scaling, CV (shared by everyone)
  evaluation.py                            record_result() → reports/results/<name>.csv; load_results() → combined table
  models_ritika.py / models_shivam.py / models_gaurav.py   each member's tuned model settings: best_models()
  registry.py                              standard model names, save/load final model, predict_risk() for the app
  check_integration.py                     python -m src.check_integration (run before every push)
notebooks/
  01_data_understanding_and_preprocessing.ipynb   Ritika (done; + .html copy to read in a browser)
  02_models_logreg_naive_bayes.ipynb              Ritika: Logistic Regression (baseline), Naive Bayes
  03_models_knn_svm_nn.ipynb                      Shivam: KNN, SVM, Neural network
  04_models_trees.ipynb                           Gaurav: Decision Tree, Random Forest, Gradient Boosting, XGBoost
  05_clustering_kmeans_gmm.ipynb                  Ritika: K-Means, GMM risk profiles
  06_final_evaluation.ipynb                       Shivam: final comparison + one-time test (later)
app/streamlit_app.py                              Gaurav: Streamlit app (later)
models/                                    fitted preprocessors (+ final model later)
reports/figures/                           EDA figures for the report
```

## Setup (each member, once)

Needs **Python 3.12 or newer**.

```bash
python -m venv .venv
# Windows:     .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

In VS Code, choose the `.venv` interpreter as the notebook kernel (top right of the notebook → Select Kernel).

## Data

The data comes with the team zip in `data/`. To rebuild everything from the raw file:

```bash
python -m src.preprocessing
```

Source: Kaggle, a processed version of the *Cardiovascular Disease dataset*. **TODO (Ritika): add the exact Kaggle URL, the download date and the licence.** The data is excluded from git; do not commit it.

## Start a model notebook

```python
import sys; sys.path.insert(0, "..")
from src.preprocessing import load_splits, build_preprocessor, CV
from src.evaluation import record_result
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

pipe = Pipeline([("prep", build_preprocessor(scale=False)),      # scale=True for LR/KNN/SVM/MLP/K-Means
                 ("model", RandomForestClassifier(random_state=42, n_jobs=-1))])
search = GridSearchCV(pipe, {"model__max_depth": [8, 12, None]}, cv=CV, scoring="roc_auc")
search.fit(X_train, y_train)

record_result("Random Forest", "Gaurav", search, X_val, y_val, notes="...")   # adds a row to the comparison table
```

## Comparing all models at the end

```python
from src.evaluation import load_results
load_results()      # every model, sorted by validation ROC-AUC
```
