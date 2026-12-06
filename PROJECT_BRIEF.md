# Project Brief — Heart Disease Risk Classification

**Course:** AIT511 Machine Learning — Course Project II · **Marks:** 15 · **Deadline:** 10 December 2026
**Team (3):** Ritika, Shivam, Gaurav
**Chosen problem:** 3.6 Heart Disease Risk Classification (we pick **one** problem only)
**Dataset:** `cardio_data_processed.csv`: 68,205 patient records, target `cardio` (CVD present: 1/0)

---

## 1. Problem statement (3.6)

> Build a classification model that predicts whether a record indicates the presence of heart disease using relevant demographic, clinical, and examination attributes. Compare models and discuss the importance of recall, specificity, and other suitable evaluation metrics. This is an educational exercise and must not be presented as a medical diagnostic system.

## 2. Requirements we must meet

### 2.1 Dataset and problem formulation
- Dataset source (URL, access date, file name, licence), description, number of rows and features, target, feature types, and why we chose it.
- Any assumptions or transformations used to define the task.

### 2.2 EDA
- Feature distributions, target distribution, missing values, outliers, relationships between variables.
- Class balance check.
- Every plot needs an explanation of what it shows, not just the figure.

### 2.3 Preprocessing and feature engineering
- Missing values, duplicates, outliers, categorical encoding, scaling, feature selection and engineering, each justified.
- **No target leakage.** Preprocessing is fitted on training data only. Use pipelines.

### 2.4 Model experimentation
- Course list: Logistic Regression (L1/L2), Naive Bayes, LDA, Decision Tree, Random Forest, Gradient Boosting, SVC.
- **Our final list (9 supervised models):** Logistic Regression (L1/L2), Naive Bayes, KNN, SVM, Neural Network (MLP), Decision Tree, Random Forest, Gradient Boosting, XGBoost.
- Unsupervised, where meaningful: **K-Means and GMM**. These support the task; they do not replace it.
- **Dropped by team decision: LDA and PCA.** The course says to explain why a method is or is not applicable, so the report must justify both (see section 3.1).
- **For every model:** name, configuration and hyperparameters, best CV score, and key learnings.
- **One consolidated model-comparison table.** One validation strategy for everyone. The test set is never used for tuning.

### 2.5 Evaluation
- Confusion matrix, accuracy, precision, recall, F1, ROC-AUC. Also **specificity** (asked for in 3.6).
- Justify the primary metric. Compare models, discuss strengths and limitations, and choose the final model from validation evidence.

### 2.6 Streamlit app (must run live at the demo)
- Input form for the features.
- Loads the saved model and preprocessing pipeline.
- Shows the prediction and the class probability.
- Visualisations: model comparison, feature importance, confusion matrix.
- Explains the problem, intended use and limitations. Clear disclaimer: **not a medical diagnostic tool**.
- Instructions for running it locally.

### 2.7 Final report (PDF)
1. Problem statement and motivation
2. Dataset: source, description, target, justification
3. EDA and observations
4. Preprocessing and feature engineering, with justification
5. Models tried, configurations, best scores
6. Model comparison, evaluation, discussion
7. Final model selection and reasoning
8. Streamlit screenshots and functionality
9. Limitations, ethics, improvements

### 2.8 Submission
Report PDF · notebooks and source code · Streamlit code · saved model and pipeline · `requirements.txt` · README · dataset link (we do not redistribute the data).

### 2.9 Rubric

| Component | Marks |
|---|---|
| Dataset selection, understanding and EDA | 2 |
| Preprocessing and feature engineering | 2 |
| Variety of models and experimental analysis | 3 |
| Streamlit application and demo | 3 |
| Final report and viva | 5 |

**In the viva, anyone can be asked about any part.** Everyone must read every notebook.

---

## 3. Task division

Each person has **3 models + 1 big task**. Models are grouped by family, so each person tunes models that share the same preprocessing and the same ideas, and can explain them as a group in the viva.

| | **Ritika** | **Shivam** | **Gaurav** |
|---|---|---|---|
| **Area** | Data, probabilistic/linear models, clustering | Distance, kernel and neural models, plus final evaluation | Tree models and the Streamlit app |
| **Big task** | ✅ Preprocessing (done): EDA, cleaning, feature engineering, split, scaling, `src/preprocessing.py` | Final evaluation: comparison table, decision threshold (recall vs specificity), **one-time test-set evaluation** | **Streamlit app**: input form, prediction and probability, model-comparison chart, feature importance, confusion matrix, disclaimer |
| **Models** | 1. **Logistic Regression L1/L2 (baseline)** <br> 2. Gaussian Naive Bayes <br> 3. K-Means + GMM risk profiles (unsupervised) | 1. KNN <br> 2. SVM (linear and RBF) <br> 3. Neural network (`MLPClassifier`) | 1. Decision Tree <br> 2. Random Forest <br> 3. Gradient Boosting + **XGBoost** (both boosting) <br> + feature importance |
| **Preprocessor** | `scale=True` (LR, K-Means/GMM), `scale=False` (NB) | `scale=True` | `scale=False` |
| **Files** | `notebooks/01_data_understanding_and_preprocessing.ipynb` ✅ <br> `notebooks/02_models_logreg_naive_bayes.ipynb` <br> `notebooks/05_clustering_kmeans_gmm.ipynb` | `notebooks/03_models_knn_svm_nn.ipynb` <br> `notebooks/06_final_evaluation.ipynb` | `notebooks/04_models_trees.ipynb` <br> `app/streamlit_app.py` |
| **Report sections** | 1–4, model write-ups for LR/NB, clustering · assembles the report | Model write-ups for KNN/SVM/MLP, 6–7 | Model write-ups for the trees, 8 |
| **Shared** | Section 9 (limitations and ethics), README, viva rehearsal | | |

**Why this is fair:** each person tunes 3 model families and owns one major deliverable. Ritika's preprocessing is already done (4 rubric marks of work), so she also takes the baseline and report assembly. Shivam's models are the slowest to tune (KNN, SVM and MLP all need scaled data and subsampling), so he gets no app work. Gaurav's four tree models share one pipeline and tune quickly, which leaves time for the app (3 marks). **Everyone must still understand every part for the viva.**

### 3.1 Why LDA and PCA are not used (for the report)
- **LDA:** it is a linear classifier, like logistic regression, but it also assumes every feature is normally distributed with equal covariance in both classes. Our data breaks that assumption: there are 9 ordinal and binary features (cholesterol, glucose, smoking…) and skewed BMI and weight. Logistic regression makes no such assumption and already gives the linear baseline, so LDA would add little to the comparison.
- **PCA:** there are only 17 features against 47,603 training rows, so there is no dimensionality problem to solve. PCA components would also make the model harder to explain (an aim of 3.6), and tree models do not benefit from rotated features. Collinearity (weight–BMI, systolic–diastolic) is handled by L1/L2 regularisation in logistic regression instead.

## 4. Data split (the same for everyone)

| Set | Rows | Share | Used for |
|---|---|---|---|
| Train | 47,603 | 70% | Fit and tune (5-fold stratified CV inside train) |
| Validation | 10,201 | 15% | Compare all tuned models, choose final model and threshold |
| Test | 10,201 | 15% | **Once**, for the final model only |

All three sets have 49.4% CVD. The files are in `data/processed/`.

## 5. Rules for model notebooks (so the comparison at the end is fair)

The full integration contract (standard model names, hand-off files, Git workflow, integration-day plan) is in **`docs/Team_Handbook_Code_Distribution.pdf`**.

1. Start from the shared code. Do not re-clean the data yourself.
   ```python
   import sys; sys.path.insert(0, "..")
   from src.preprocessing import load_splits, build_preprocessor, CV
   from src.evaluation import record_result
   X_train, X_val, X_test, y_train, y_val, y_test = load_splits()
   ```
2. Put the preprocessor **inside** a `Pipeline`: `build_preprocessor(scale=True)` for Logistic Regression, KNN, SVM, MLP and K-Means/GMM; `scale=False` for trees and Naive Bayes.
3. Tune with `GridSearchCV` or `RandomizedSearchCV(cv=CV, scoring="roc_auc")` on **train only**.
4. After each model, call `record_result("Model name", "Your name", search, X_val, y_val, notes="...")`. It saves one row to your own file `reports/results/<your name>.csv`, with the CV ROC-AUC and the validation ROC-AUC, PR-AUC, accuracy, precision, recall, specificity, F1 and confusion-matrix counts. `load_results()` combines everyone's files into **the consolidated comparison table** and also saves it as `reports/model_comparison.csv`.
5. **Never touch `X_test`.** Shivam evaluates the final chosen model on it once.
6. RBF-SVM and KNN are slow on 47k rows. Tune on a stratified 10–15k subsample of train, then refit the best setting on the full train set. Write that in `notes`.
7. **Primary metric: ROC-AUC** (threshold-free, good for balanced classes). **Recall** is reported next to it, because missing a disease case costs more than a false alarm.
8. When your tuning is finished, copy your best settings into `src/models_<your name>.py` (`best_models()`), then run `python -m src.check_integration` before pushing.
9. Baseline to beat (logistic regression, default settings): CV ROC-AUC 0.792 · validation ROC-AUC 0.782, recall 0.656, accuracy 0.723.

## 6. Collaboration setup

**GitHub for everyone's own work, and VS Code Live Share when you work together.**

### a) GitHub public repository: the main workspace
- Ritika creates a **public** repo, pushes this folder, and adds Shivam and Gaurav as collaborators (Settings → Collaborators).
- Each person works on their own branch (`ritika-models`, `shivam-models`, `gaurav-trees-app`) and merges through pull requests. Each person owns different notebook files, so merge conflicts are rare.
- Each person's results go to their own file in `reports/results/`, so results never cause merge conflicts. Commit and push that file along with your notebook.
- The data is **not** in git (`.gitignore`). Shivam and Gaurav copy the `data/` folder from the shared zip into their clone.

### b) VS Code Live Share: everyone in the same VS Code session
- Yes, all three can work in the **same VS Code**. Install the *Live Share* extension (Microsoft). Ritika clicks **Live Share → Share** and sends the link; Shivam and Gaurav open it in their own VS Code (or in a browser).
- Everyone edits the same files live, with separate cursors. You can share the terminal and the running Streamlit app, and follow each other's cursor.
- Limits: code runs on the **host's laptop** (Ritika's), so heavy tuning by three people at once will be slow, and the session ends when the host closes VS Code. Use it for joint sessions: the final model comparison, wiring the model into Streamlit, and rehearsing the viva.

## 7. Timeline (deadline 10 Dec 2026)

| Date | Ritika | Shivam | Gaurav |
|---|---|---|---|
| **Dec 7** | ✅ Preprocessing done · share zip · create GitHub repo · Logistic Regression, Naive Bayes | Set up · KNN | Set up · Decision Tree, Random Forest |
| **Dec 8** | K-Means/GMM · draft report sections 1–4 | SVM, MLP | Gradient Boosting, XGBoost, feature importance · Streamlit skeleton |
| **Dec 9** | Report assembly | **Live Share session:** compare all models, choose the final one, single test evaluation | Streamlit with the final model · screenshots |
| **Dec 10** | Report PDF · README check · **viva rehearsal together** · submit | | |
