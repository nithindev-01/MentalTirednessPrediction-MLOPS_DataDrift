"""Evaluate the selected regression champion on the untouched test split."""
from pathlib import Path
import json
import argparse
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    median_absolute_error, explained_variance_score, max_error,
)

ROOT = Path(__file__).resolve().parents[1]
TARGET = "mental_tiredness_score"
REFERENCE_PATH = ROOT / "data" / "processed" / "train.csv"
REPORT_DIR = ROOT / "reports"
INFERENCE_LOG_PATH = ROOT / "data" / "monitoring" / "inference_logs.csv"
ALPHA = 0.05

def evaluate_predictions(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "explained_variance": float(explained_variance_score(y_true, y_pred)),
        "max_error": float(max_error(y_true, y_pred)),
    }

def main():
    model_path = ROOT / "models" / "model.pkl"
    test_path = ROOT / "data" / "processed" / "test.csv"
    if not model_path.exists() or not test_path.exists():
        raise FileNotFoundError("Run the ingestion, preprocessing, feature engineering and model-building stages first.")
    model = joblib.load(model_path)
    test = pd.read_csv(test_path)
    if TARGET not in test:
        raise ValueError(f"Test data is missing target column '{TARGET}'.")
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
    predictions = model.predict(X_test)
    metrics = evaluate_predictions(y_test, predictions)
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    # Retain the historical root metrics path for compatibility with older tooling.
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    print("Final regression metrics:")
    for key, value in metrics.items():
        print(f"  {key:22s} {value:.5f}")
    print(f"Saved metrics to {reports / 'metrics.json'}")


if __name__ == "__main__":
    main()