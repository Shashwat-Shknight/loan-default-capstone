"""Train, tune, compare models and save the best pipeline.

Notes (kept simple on purpose):
- We one-hot encode categoricals → sparse matrix.
- SMOTE on sparse one-hot can be problematic.
- So we use RandomOverSampler (upsampling) to satisfy imbalance requirement safely.

Example:
  python -m src.train --data data/raw/Loan_Default.csv --target Status --out models --reports reports
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, RocCurveDisplay
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

import joblib
import mlflow
import matplotlib.pyplot as plt


def build_preprocessor(num_features, cat_features, numeric_scaler='standard'):
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler() if numeric_scaler == 'standard' else MinMaxScaler())
    ])

    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=True))
    ])

    return ColumnTransformer([
        ('num', num_pipe, num_features),
        ('cat', cat_pipe, cat_features)
    ])


def evaluate(est, X_test, y_test):
    pred = est.predict(X_test)
    metrics = {
        'accuracy': float(accuracy_score(y_test, pred)),
        'precision': float(precision_score(y_test, pred, zero_division=0)),
        'recall': float(recall_score(y_test, pred, zero_division=0)),
        'f1': float(f1_score(y_test, pred, zero_division=0)),
    }

    proba = None
    if hasattr(est, 'predict_proba'):
        proba = est.predict_proba(X_test)[:, 1]
        metrics['roc_auc'] = float(roc_auc_score(y_test, proba))
    else:
        metrics['roc_auc'] = None

    cm = confusion_matrix(y_test, pred)
    return metrics, cm, proba


def save_confusion(cm, outpath: Path, title: str):
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha='center', va='center')
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


def save_roc(y_test, proba, outpath: Path, title: str):
    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--target', default='Status')
    ap.add_argument('--out', default='models')
    ap.add_argument('--reports', default='reports')
    ap.add_argument('--test-size', type=float, default=0.2)
    ap.add_argument('--random-state', type=int, default=42)
    ap.add_argument('--mlflow-uri', default=None)
    ap.add_argument('--experiment', default='loan-default')
    ap.add_argument('--knn-sample', type=int, default=50000)
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(args.reports); rep_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data).drop_duplicates()
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found")

    y = df[args.target]
    X = df.drop(columns=[args.target])

    if y.dtype == 'O':
        y = y.map({'Default': 1, 'Non-Default': 0, 'Yes': 1, 'No': 0}).fillna(y)
    y = pd.to_numeric(y, errors='coerce')
    mask = ~y.isna()
    X, y = X.loc[mask], y.loc[mask].astype(int)

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_features = [c for c in X.columns if c not in num_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    if args.mlflow_uri:
        mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment)

    sampler = RandomOverSampler(random_state=args.random_state)

    pre_std = build_preprocessor(num_features, cat_features, numeric_scaler='standard')
    pre_mm = build_preprocessor(num_features, cat_features, numeric_scaler='minmax')

    candidates = [
        (
            'logreg',
            ImbPipeline([('preprocess', pre_std), ('sampler', sampler), ('model', LogisticRegression(max_iter=3000, n_jobs=-1))]),
            {'model__C': [0.1, 1.0, 5.0]}
        ),
        (
            'dtree',
            ImbPipeline([('preprocess', pre_std), ('sampler', sampler), ('model', DecisionTreeClassifier(random_state=args.random_state))]),
            {'model__max_depth': [None, 5, 10, 15], 'model__min_samples_leaf': [1, 5, 10]}
        ),
        (
            'rf',
            ImbPipeline([('preprocess', pre_std), ('sampler', sampler), ('model', RandomForestClassifier(random_state=args.random_state, n_jobs=-1))]),
            {'model__n_estimators': [200, 400], 'model__max_depth': [None, 10, 20], 'model__min_samples_leaf': [1, 5, 10]}
        ),
        (
            'nb',
            ImbPipeline([('preprocess', pre_mm), ('sampler', sampler), ('model', MultinomialNB())]),
            {'model__alpha': [0.1, 1.0, 5.0]}
        ),
        (
            'knn',
            ImbPipeline([('preprocess', pre_std), ('sampler', sampler), ('model', KNeighborsClassifier())]),
            {'model__n_neighbors': [5, 15, 35], 'model__weights': ['uniform', 'distance']}
        )
    ]

    rows = []
    best_name, best_est, best_f1 = None, None, -1.0

    with mlflow.start_run(run_name='dataset_profile'):
        mlflow.log_param('rows', len(df))
        mlflow.log_param('features', X.shape[1])
        mlflow.log_param('target', args.target)
        mlflow.log_dict({'class_counts': y.value_counts().to_dict()}, 'dataset_profile.json')

    for name, pipe, grid in candidates:
        with mlflow.start_run(run_name=name):
            mlflow.log_param('model', name)

            Xtr, ytr = X_train, y_train
            if name == 'knn' and len(X_train) > args.knn_sample:
                idx = np.random.RandomState(args.random_state).choice(len(X_train), args.knn_sample, replace=False)
                Xtr = X_train.iloc[idx]
                ytr = y_train.iloc[idx]
                mlflow.log_param('knn_subsample', args.knn_sample)

            gs = GridSearchCV(pipe, grid, cv=3, n_jobs=-1, scoring='f1')
            gs.fit(Xtr, ytr)

            est = gs.best_estimator_
            mlflow.log_params(gs.best_params_)

            metrics, cm, proba = evaluate(est, X_test, y_test)
            for k, v in metrics.items():
                if v is not None:
                    mlflow.log_metric(k, v)

            # Save per-model
            joblib.dump(est, out_dir / f'{name}_best.pkl')

            # Save plots
            cm_path = rep_dir / f'{name}_confusion.png'
            save_confusion(cm, cm_path, f'Confusion Matrix: {name}')
            mlflow.log_artifact(str(cm_path), artifact_path='reports')

            if proba is not None:
                roc_path = rep_dir / f'{name}_roc.png'
                save_roc(y_test, proba, roc_path, f'ROC Curve: {name}')
                mlflow.log_artifact(str(roc_path), artifact_path='reports')

            rows.append({'model': name, **metrics})
            if metrics['f1'] > best_f1:
                best_name, best_est, best_f1 = name, est, metrics['f1']

    # Save champion
    joblib.dump(best_est, out_dir / 'best_model.pkl')

    comp = pd.DataFrame(rows).sort_values('f1', ascending=False)
    comp.to_csv(out_dir / 'model_comparison.csv', index=False)

    print('Best model:', best_name)
    print('Best F1:', best_f1)


if __name__ == '__main__':
    main()
