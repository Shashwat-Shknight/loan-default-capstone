import json
import os
from pathlib import Path

import joblib
import pandas as pd


def init():
    global model
    model_dir = os.getenv('AZUREML_MODEL_DIR')
    if model_dir:
        p = Path(model_dir)
        candidates = list(p.rglob('best_model.pkl')) + list(p.rglob('*.pkl'))
        if not candidates:
            raise FileNotFoundError(f'No model file found in {model_dir}')
        model_path = candidates[0]
    else:
        model_path = Path(__file__).resolve().parent.parent / 'models' / 'best_model.pkl'

    model = joblib.load(model_path)


def run(raw_data):
    try:
        data = json.loads(raw_data) if isinstance(raw_data, str) else raw_data
        records = [data] if isinstance(data, dict) else data
        df = pd.DataFrame(records)
        probs = model.predict_proba(df)[:, 1].tolist() if hasattr(model, 'predict_proba') else [0.0] * len(df)
        preds = (pd.Series(probs) >= 0.5).astype(int).tolist()
        return {'default_probability': probs, 'prediction': preds}
    except Exception as e:
        return {'error': str(e)}
