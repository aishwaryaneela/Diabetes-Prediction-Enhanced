# Diabetes Prediction Pro

An improved, production-style rebuild of the classic "Pima Indians Diabetes"
ML portfolio project — the kind of repo `TensorTitans01/Diabetes-prediction`
represents. This version fixes the common shortcuts those beginner repos take
and adds explainability + a real interactive app.

## What's better here than a typical version of this project

| Typical beginner repo | This project |
|---|---|
| Trains directly on raw data, including biologically impossible `0` values for Glucose/BMI/BloodPressure/etc. | Zeros in clinical columns are treated as missing and imputed with `KNNImputer` inside a `Pipeline` (no leakage) |
| One `train_test_split`, one accuracy number | 5-fold stratified CV screening across 5 models, evaluated on ROC-AUC/F1/precision/recall (accuracy alone is misleading on a ~65/35 imbalanced dataset) |
| Hyperparameters left at sklearn defaults | `RandomizedSearchCV` tuning of the top 3 models from the screening stage |
| Raw model score treated as a probability | `CalibratedClassifierCV` (isotonic) so the output is an actually-meaningful risk percentage |
| Black-box prediction ("you are diabetic / not diabetic") | SHAP explanations per prediction — which factors pushed risk up or down, and by how much |
| Static notebook only | Full interactive Streamlit app: single prediction, model comparison dashboard, batch CSV upload |

## Project structure

```
diabetes-prediction-pro/
├── data/
│   ├── diabetes_raw.csv          # Pima Indians Diabetes dataset (768 patients)
│   └── diabetes_clean.csv        # after zero->NaN cleaning
├── models/
│   ├── final_model.joblib             # calibrated model used by the app
│   └── best_pipeline_uncalibrated.joblib  # used for SHAP (needs raw tree/linear model)
├── artifacts/
│   ├── shap_explainer.joblib
│   ├── metadata.json              # all metrics, best params, feature ranges
│   └── train_transformed_sample.csv
├── prepare_data.py                # loads + cleans raw data
├── train.py                       # full training pipeline (screen -> tune -> calibrate -> explain)
├── app.py                         # Streamlit app
├── requirements.txt
└── README.md
```

## Dataset

[Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)
(National Institute of Diabetes and Digestive and Kidney Diseases). 768 female
patients of Pima Indian heritage, age 21+, with 8 diagnostic features and a
binary `Outcome` (1 = diabetic).

## How to run

```bash
pip install -r requirements.txt

# 1. Clean the data (optional standalone step; train.py does this internally too)
python prepare_data.py

# 2. Train: screens 5 models, tunes the top 3, calibrates the winner,
#    builds the SHAP explainer, and saves everything to models/ and artifacts/
python train.py

# 3. Launch the app
streamlit run app.py
```

## Modeling pipeline (`train.py`)

1. **Clean**: zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`,
   `BMI` are converted to `NaN` (they're missing-data placeholders in the
   original dataset, not real zero readings).
2. **Split**: stratified 80/20 train/test split.
3. **Screen**: `LogisticRegression`, `RandomForest`, `GradientBoosting`,
   `XGBoost`, `SVM` — each wrapped in a `Pipeline(KNNImputer -> StandardScaler
   -> model)` — evaluated with 5-fold stratified CV on ROC-AUC, F1,
   precision, recall, accuracy.
4. **Tune**: the top 3 models by CV ROC-AUC go through
   `RandomizedSearchCV` (40 iterations, 5-fold CV, optimizing ROC-AUC).
5. **Evaluate**: all tuned models scored on the held-out test set; best
   ROC-AUC wins.
6. **Calibrate**: `CalibratedClassifierCV` (isotonic, 5-fold internal CV) on
   the winning model so `predict_proba` outputs are trustworthy probabilities.
7. **Explain**: a SHAP explainer (`TreeExplainer` for tree models,
   `LinearExplainer` for logistic regression, `KernelExplainer` fallback for
   SVM) is fit and saved for per-prediction explanations in the app.

All results — CV scores, tuned hyperparameters, test metrics, feature ranges
— are saved to `artifacts/metadata.json` so the app never has to recompute
anything.

## App (`app.py`)

- **Predict tab**: enter a patient's 8 values, get a calibrated risk
  percentage + gauge, plus a SHAP bar chart showing exactly which factors
  raised or lowered this specific patient's risk and by how much, with a
  plain-language interpretation of the top 3 drivers.
- **Model Comparison tab**: CV and test-set metrics for every model in the
  zoo, so the "best model" choice is transparent rather than hardcoded.
- **Batch Predict tab**: upload a CSV of multiple patients, get risk scores
  and categories for all of them, download the results, see the risk
  distribution.

## Disclaimer

This is an educational/portfolio project trained on a small (768-patient),
single-population historical dataset. It is **not** a medical device and
must never be used for actual diagnosis or treatment decisions — consult a
qualified healthcare professional for real health concerns.
