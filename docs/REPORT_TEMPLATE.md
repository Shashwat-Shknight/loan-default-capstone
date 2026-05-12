# Capstone Report — Loan Default Prediction

*(This template is intentionally written in a natural, “intern-written but serious” style.)*

## 1) Objective
Predict whether a loan will default using historical application data. Target: `Status` (0/1).

## 2) Dataset Overview
- Rows: 148670
- Columns: 34
- Class distribution: {'0': 112031, '1': 36639}

### Missing values (top 10)
{
  "Upfront_charges": 39642,
  "Interest_rate_spread": 36639,
  "rate_of_interest": 36439,
  "dtir1": 24121,
  "property_value": 15098,
  "LTV": 15098,
  "income": 9150,
  "loan_limit": 3344,
  "approv_in_adv": 908,
  "age": 200
}

## 3) Data Cleaning
- Dropped duplicate rows.
- Converted target to numeric (0/1) and removed rows with missing labels.
- Handled missing values inside the preprocessing pipeline:
  - Numeric: median imputation
  - Categorical: most-frequent imputation

## 4) EDA (attach screenshots)
- Target distribution (`reports/target_distribution.png`)
- Correlation heatmap (`reports/correlation_heatmap.png`)
- A few feature distributions (`reports/dist_*.png`)

## 5) Preprocessing
- One-hot encoding for categorical features.
- Scaling for numeric features.
- Saved everything as one pipeline to avoid train-vs-inference mismatch.

## 6) Handling Class Imbalance
Dataset is imbalanced, so I used **RandomOverSampler** (upsampling) during training. This is stable with sparse one-hot features.

## 7) Models + Tuning
Trained and tuned:
- Logistic Regression
- Decision Tree
- Random Forest
- Naive Bayes
- KNN

Used GridSearchCV (3-fold) and maximized **F1-score**.

## 8) Evaluation
Metrics:
- Accuracy, Precision, Recall, F1
- ROC-AUC + ROC curve
- Confusion matrix

Artifacts to attach:
- `models/model_comparison.csv`
- `reports/*_confusion.png`
- `reports/*_roc.png`
- `models/best_model.pkl`

## 9) FastAPI Deployment
- Local API using FastAPI + Uvicorn
- Endpoint: `/predict`
- Swagger screenshot: `http://127.0.0.1:8000/docs`

## 10) Azure Deployment
- Registered model on Azure ML
- Deployed Managed Online Endpoint
- Attach endpoint test screenshot + response

## 11) Repro Steps
```bash
python -m src.eda --data data/raw/Loan_Default.csv --target Status --out reports
python -m src.train --data data/raw/Loan_Default.csv --target Status --out models --reports reports
uvicorn api.main:app --reload
```
