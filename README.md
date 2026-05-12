# Loan Default Prediction — End-to-End

This repository covers the capstone requirements: **EDA → 5 models → tuning → evaluation → saved model → FastAPI → Azure deployment**.

## Dataset
- Place the CSV at: `data/raw/Loan_Default.csv`
- Target column: `Status`

## Run locally
### 1) Setup
```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) EDA (screenshots)
```bash
python -m src.eda --data data/raw/Loan_Default.csv --target Status --out reports
```

### 3) Train + compare
```bash
python -m src.train --data data/raw/Loan_Default.csv --target Status --out models --reports reports
```

### 4) Run API
```bash
uvicorn api.main:app --reload
```
Open Swagger UI: http://127.0.0.1:8000/docs

## Deploy on Azure ML
1) Fill `mlops/config.json`
2) `az login`
3) Deploy:
```bash
python -m mlops.register_and_deploy --model-path models/best_model.pkl --endpoint-name loan-default-ep
```
