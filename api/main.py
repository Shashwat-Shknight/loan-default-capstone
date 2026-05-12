from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI

from .schema import LoanApplication, PredictionOut

MODEL_PATH = (Path(__file__).resolve().parent.parent / 'models' / 'best_model.pkl')

app = FastAPI(title='Loan Default Prediction API', version='1.0')


@app.on_event('startup')
def load_model():
    global model
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': model is not None}


@app.post('/predict', response_model=PredictionOut)
def predict(payload: LoanApplication):
    if model is None:
        return PredictionOut(default_probability=0.0, prediction=0)

    df = pd.DataFrame([payload.model_dump(by_alias=True)])

    proba = float(model.predict_proba(df)[:, 1][0]) if hasattr(model, 'predict_proba') else 0.0
    pred = int(proba >= 0.5)
    return PredictionOut(default_probability=proba, prediction=pred)
