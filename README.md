# 🩺 Diabetes Prediction Pro

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/streamlit-app-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-active-brightgreen)

An end-to-end machine learning project that predicts diabetes risk from
diagnostic measurements, with proper missing-data handling, multi-model
comparison, hyperparameter tuning, probability calibration, SHAP
explainability, and an interactive Streamlit app.

> ⚠️ **Disclaimer**: This is an educational/portfolio project trained on a
> small, single-population historical dataset. It is **not** a medical
> device and must never be used for real diagnosis or treatment decisions.
> Consult a qualified healthcare professional for any actual health concern.

---

## Table of contents

- [Overview](#overview)
- [Demo](#demo)
- [Project structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Modeling pipeline](#modeling-pipeline)
- [Results](#results)
- [App features](#app-features)
- [Tech stack](#tech-stack)
- [License](#license)

---

## Overview

Most beginner "diabetes prediction" projects train a single model on raw
data and report one accuracy number. This project instead treats it like a
real applied-ML task:

- **Missing data isn't ignored.** The Pima Indians dataset encodes missing
  clinical readings as `0`, which is physiologically impossible for fields
  like Glucose or BMI. Those zeros are converted to `NaN` and imputed with
  `KNNImputer` inside a scikit-learn `Pipeline`, so there's no data leakage
  between train and test folds.
- **Five models are compared, not assumed.** Logistic Regression, Random
  Forest, Gradient Boosting, XGBoost, and SVM are all screened with 5-fold
  stratified cross-validation on ROC-AUC, F1, precision, and recall —
  accuracy alone is misleading on this ~65/35 imbalanced dataset.
- **The top models are actually tuned**, via `RandomizedSearchCV`, rather
  than left at library defaults.
- **The winning model is calibrated** (`CalibratedClassifierCV`, isotonic)
  so its output is a genuinely meaningful risk percentage instead of a raw,
  overconfident score.
- **Every prediction is explainable.** A SHAP explainer shows exactly which
  input features pushed an individual patient's risk up or down, and by how
  much — not just a black-box "diabetic / not diabetic" label.

## Demo

Run the app locally (see [Usage](#usage)) to get:

- A single-patient risk gauge with a SHAP feature-contribution chart
- A model comparison dashboard (CV + test metrics for all 5 candidate models)
- Batch prediction from an uploaded CSV of multiple patients

<img width="1853" height="663" alt="image" src="https://github.com/user-attachments/assets/038bc4fd-ef5f-469a-895e-be6b0a5a7ce7" />

## Project structure

```
diabetes-prediction/
├── data/
│   ├── diabetes_raw.csv                   # Pima Indians Diabetes dataset (768 patients)
│   └── diabetes_clean.csv                 # after zero -> NaN cleaning
├── models/
│   ├── final_model.joblib                 # calibrated model used by the app
│   └── best_pipeline_uncalibrated.joblib  # used for SHAP (needs raw tree/linear model)
├── artifacts/
│   ├── shap_explainer.joblib
│   ├── metadata.json                      # CV/test metrics, best params, feature ranges
│   └── train_transformed_sample.csv
├── prepare_data.py                        # loads + cleans raw data
├── train.py                               # full pipeline: screen -> tune -> calibrate -> explain
├── app.py                                 # Streamlit app
├── requirements.txt
└── README.md
```

## Dataset

[Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv),
originally from the National Institute of Diabetes and Digestive and Kidney
Diseases. 768 female patients of Pima Indian heritage, age 21+, with 8
diagnostic features and a binary `Outcome` label (1 = diabetic).

| Feature | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration (2-hr oral glucose tolerance test) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skinfold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/mL) |
| `BMI` | Body Mass Index |
| `DiabetesPedigreeFunction` | Genetic/family diabetes likelihood score |
| `Age` | Age in years |
| `Outcome` | Target: 1 = diabetic, 0 = non-diabetic |

## Installation

```bash
git clone repository_link
cd diabetes-prediction
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# 1. Clean the raw data (optional standalone step — train.py also does this internally)
python prepare_data.py

# 2. Train: screens 5 models, tunes the top 3, calibrates the winner,
#    builds the SHAP explainer, and saves everything to models/ and artifacts/
python train.py

# 3. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. A pre-trained model is already
included in `models/`, so you can skip straight to step 3 if you just want
to try the app.

## Modeling pipeline

`train.py` runs the following stages end-to-end:

1. **Clean** — zeros in `Glucose`, `BloodPressure`, `SkinThickness`,
   `Insulin`, and `BMI` are converted to `NaN` (missing-data placeholders,
   not real zero readings).
2. **Split** — stratified 80/20 train/test split.
3. **Screen** — Logistic Regression, Random Forest, Gradient Boosting,
   XGBoost, and SVM, each wrapped in a
   `Pipeline(KNNImputer → StandardScaler → model)`, evaluated with 5-fold
   stratified cross-validation on ROC-AUC, F1, precision, recall, and
   accuracy.
4. **Tune** — the top 3 models by CV ROC-AUC go through
   `RandomizedSearchCV` (40 iterations, 5-fold CV, optimizing ROC-AUC).
5. **Evaluate** — all tuned models are scored on the held-out test set;
   the best ROC-AUC wins.
6. **Calibrate** — `CalibratedClassifierCV` (isotonic, 5-fold internal CV)
   is applied to the winning model so `predict_proba` outputs are
   trustworthy probabilities.
7. **Explain** — a SHAP explainer (`TreeExplainer` for tree models,
   `LinearExplainer` for logistic regression, `KernelExplainer` as a
   fallback for SVM) is fit and saved for per-prediction explanations in
   the app.

All results — CV scores, tuned hyperparameters, test metrics, feature
ranges — are saved to `artifacts/metadata.json` so the app never has to
recompute anything at runtime.

## Results

5-fold CV screening (default hyperparameters), ranked by ROC-AUC:

| Model | ROC-AUC | F1 | Recall |
|---|---|---|---|
| Logistic Regression | 0.842 | 0.661 | 0.589 |
| Random Forest | 0.824 | 0.623 | 0.575 |
| SVM | 0.824 | 0.635 | 0.570 |
| Gradient Boosting | 0.810 | 0.623 | 0.594 |
| XGBoost | 0.781 | 0.610 | 0.589 |

After tuning the top 3 (Logistic Regression, Random Forest, SVM) with
`RandomizedSearchCV`, **Logistic Regression** won with a CV ROC-AUC of
**0.843**. On the held-out test set, the final calibrated model achieves:

| Metric | Score |
|---|---|
| ROC-AUC | 0.807 |
| Accuracy | 0.695 |
| Precision | 0.571 |
| Recall | 0.519 |
| F1 | 0.544 |

*(Numbers come from `artifacts/metadata.json` after running `train.py`;
re-running with a different random seed or dataset split will shift them
slightly.)*

## App features

- **Predict tab** — enter a patient's 8 values, get a calibrated risk
  percentage with a gauge chart, plus a SHAP bar chart showing exactly
  which factors raised or lowered *this specific patient's* risk and by
  how much, with a plain-language summary of the top 3 drivers.
- **Model Comparison tab** — CV and test-set metrics for every model in the
  zoo, so the "best model" choice is transparent rather than hardcoded.
- **Batch Predict tab** — upload a CSV of multiple patients, get risk
  scores and risk categories for all of them, download the results, and
  view the risk distribution.

## Tech stack

- **Modeling**: scikit-learn, XGBoost, SHAP
- **App**: Streamlit, Plotly
- **Data**: pandas, NumPy

## License

This project is licensed under the [MIT License](LICENSE).

## Acknowledgments

- Dataset: National Institute of Diabetes and Digestive and Kidney Diseases,
  hosted via [jbrownlee/Datasets](https://github.com/jbrownlee/Datasets)
- Built as an improved take on the common "Pima Indians Diabetes prediction"
  portfolio project pattern
