# Preprocessing Summary: What Was Done and Why

**Owner:** Ritika · **Project:** AIT511 Project II, 3.6 Heart Disease Risk Classification · **Team:** Ritika, Shivam, Gaurav

Full details, code and plots: `notebooks/01_data_understanding_and_preprocessing.ipynb`. If you don't have Python set up, open the `.html` copy in a browser.

---

## 1. The dataset

| Item | Value |
|---|---|
| File | `data/raw/cardio_data_processed.csv` (from `archive.zip`, a processed version of the Kaggle *Cardiovascular Disease dataset*) |
| Records | 68,205 patients, 17 columns |
| Target | `cardio`: 1 = cardiovascular disease present, 0 = absent |
| Class balance | 49.4% CVD / 50.6% no CVD, so it is balanced and needs no resampling |
| Missing values | None |
| Inputs | Age (days), gender, height, weight, systolic BP (`ap_hi`), diastolic BP (`ap_lo`), cholesterol (1–3), glucose (1–3), smoking, alcohol, physical activity |

**Codings checked:**
- `gender` 2 = male (taller by 8.5 cm on average), 1 = female.
- `bp_category_encoded` is a plain copy of `bp_category`.
- **`bp_category` is wrong for 7,298 rows (10.7%).** Readings that the ACC/AHA guidelines put in Stage 2 (e.g. 130/90, 145/85) are labelled Stage 1. We recompute it ourselves.

## 2. EDA: key findings

1. **Blood pressure is the strongest predictor.** Spearman correlation with the target is 0.45 for systolic and 0.36 for diastolic. The CVD rate goes from 22% (Normal BP) to 78% (Stage 2).
2. **Age:** the CVD rate rises steadily, from 24% at age 39 to 71% at age 64.
3. **Cholesterol:** 44% → 60% → 76% CVD across the three levels. Glucose shows a weaker version of the same pattern.
4. **BMI and weight:** moderately higher in the CVD group (median BMI 27.4 vs 25.5).
5. **Gender, smoking and alcohol:** almost no effect, possibly because they are self-reported and under-reported. Being inactive raises the CVD rate a little (53% vs 48%).
6. **Collinear pairs:** weight–BMI (0.85) and systolic–diastolic (0.74). This matters for logistic regression (use regularisation), not for trees.
7. **Outliers:** height ranges from 55 to 250 cm, weight from 11 kg, and BMI goes up to 299. These are typing errors. BP was already limited to 90–180 / 60–120 in this file.

Figures are saved in `reports/figures/` (01–07) for the report.

## 3. Data cleaning

| Step | Rule | Rows removed |
|---|---|---|
| Drop columns | `id`, `bp_category`, `bp_category_encoded` | 0 |
| Exact duplicates | keep first | 24 |
| Conflicting duplicates | same inputs, different label → drop all copies | 34 |
| Invalid blood pressure | systolic ≤ diastolic | 5 |
| Height | keep 130–210 cm | 88 |
| Weight | keep ≥ 35 kg | 16 |
| BMI | recompute, keep 15–60 | 33 |
| **Total** | | **200 (0.29%) → 68,005 rows** |

**Why domain rules and not the IQR rule:** IQR would remove thousands of real high-blood-pressure patients, who are exactly the people the model has to recognise. We remove only values that cannot occur in an adult. All rules are fixed thresholds, not learned from the data, so applying them before the split causes no leakage.

Also: age was converted from days to years with decimals (`age / 365.25`), because the file's `age_years` is truncated.

## 4. Feature engineering

| New feature | Formula | Why |
|---|---|---|
| `is_male` | gender == 2 | Clean 0/1 encoding |
| `bmi` | weight / height(m)² | Recomputed after cleaning |
| `pulse_pressure` | ap_hi − ap_lo | Arterial-stiffness marker (ρ = 0.36 with the target) |
| `map` | (ap_hi + 2·ap_lo) / 3 | Mean arterial pressure (ρ = 0.43) |
| `bp_stage` | ACC/AHA 2017, 0–3 | Corrected BP category (ρ = 0.41) |
| `bmi_class` | WHO, 0–3 | CVD rate 27% → 40% → 50% → 62% across the classes |
| `lifestyle_risk` | smoke + alco + (1 − active) | Pools three weak habits. Weak signal, kept for feature selection to decide. |

Cholesterol, glucose, `bp_stage` and `bmi_class` stay as **ordinal integers**, because the CVD rate rises in order across their levels.

**Final features (17):** age_years, height, weight, bmi, ap_hi, ap_lo, pulse_pressure, map, cholesterol, gluc, bp_stage, bmi_class, lifestyle_risk, is_male, smoke, alco, active.

## 5. Data split

| Set | Rows | Share | CVD share | Use |
|---|---|---|---|---|
| **Train** | **47,603** | 70% | 49.4% | Fit models, tune hyperparameters (5-fold stratified CV inside train) |
| **Validation** | **10,201** | 15% | 49.4% | Compare all models, choose final model and threshold |
| **Test** | **10,201** | 15% | 49.4% | Final model only, used once |

Stratified on `cardio`, `random_state = 42`.

## 6. Scaling

- `StandardScaler` on the 13 numeric and ordinal features. The 4 binary features stay 0/1.
- **Fitted on train only**, then applied to validation and test. In the notebook, train has mean 0 and std 1 exactly; validation and test are close but not exact, which confirms there is no leakage.
- Needed for Logistic Regression, KNN, SVM, MLP, K-Means and GMM. **Not needed** for Decision Tree, Random Forest, Gradient Boosting, XGBoost or Naive Bayes.

## 7. Baseline (sanity check of the pipeline)

Logistic regression with default settings:

| | ROC-AUC | Accuracy | Recall |
|---|---|---|---|
| 5-fold CV on train | 0.792 ± 0.004 | 0.728 ± 0.004 | 0.671 ± 0.007 |
| Validation | 0.782 | 0.723 | 0.656 |

Every other model should beat this. Recall of about 0.66 means a third of CVD cases are missed at the default 0.5 threshold, so choosing the threshold matters.

## 8. Files delivered

| File | What it is | Rows × cols |
|---|---|---|
| `data/raw/cardio_data_processed.csv` | **Before processing**: original data | 68,205 × 17 |
| `data/processed/cardio_cleaned.csv` | After cleaning, before feature engineering | 68,005 × 13 |
| `data/processed/cardio_processed_full.csv` | **Complete processed dataset**: 17 features + `cardio` + `split` (train/validation/test) | 68,005 × 19 |
| `data/processed/train.csv` | Training set (unscaled) | 47,603 × 18 |
| `data/processed/validation.csv` | Validation set (unscaled) | 10,201 × 18 |
| `data/processed/test.csv` | Test set (unscaled) | 10,201 × 18 |
| `data/processed/scaled/train_scaled.csv`, `validation_scaled.csv`, `test_scaled.csv` | Same three sets, standard-scaled (scaler fitted on train) | same |
| `models/preprocessor_scaled.joblib`, `preprocessor_tree.joblib` | Fitted preprocessors (for the Streamlit app) | |
| `src/preprocessing.py` | All cleaning, feature-engineering, split and scaling code | |
| `src/evaluation.py` | `record_result()`: writes every model's scores to one comparison table | |
| `reports/figures/*.png` | 7 EDA figures | |

**Which file should I use?** For modelling, use `load_splits()` from `src/preprocessing.py` (it reads `train/validation/test.csv`) and put the scaler in a Pipeline. Use the `scaled/` CSVs only for quick experiments or plots.
