from pathlib import Path
import pandas as pd
from src.feature_engineering import add_features

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mental_tiredness.csv"

def test_raw_dataset_has_expected_target_and_features():
    data = pd.read_csv(RAW)
    assert "mental_tiredness_score" in data.columns
    assert len(data) > 100
    assert data["mental_tiredness_score"].notna().all()

def test_feature_engineering_preserves_rows_and_adds_original_features():
    data = pd.read_csv(RAW).head(10)
    result = add_features(data)
    assert len(result) == len(data)
    assert "deep_sleep_hours" in result
    assert "workload_intensity" in result
    assert (result["deep_sleep_hours"] >= 0).all()
