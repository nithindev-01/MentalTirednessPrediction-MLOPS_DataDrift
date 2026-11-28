import pandas as pd
from src.monitor_drift import compare_data, log_inference
def test_drift_monitor_handles_numeric_and_categorical_features():
    reference = pd.DataFrame({
        "numeric_feature": [1, 2, 3, 4, 5, 6],
        "category_feature": ["A", "A", "B", "B", "A", "B"],
    })
    current = pd.DataFrame({
        "numeric_feature": [20, 21, 22, 23, 24, 25],
        "category_feature": ["C", "C", "C", "C", "C", "C"],
    })
    summary, details = compare_data(reference, current)
    assert summary["features_tested"] == 2
    assert set(details["method"]) == {"Kolmogorov-Smirnov", "Chi-square"}
    assert summary["drift_detected"] is True


def test_prediction_inputs_can_be_logged_for_monitoring(tmp_path):
    log_path = tmp_path / "inference_logs.csv"
    inputs = pd.DataFrame({"sleep_hours": [7.0], "workload_score": [5.0],
                           "context_switch_count": [3], "deep_sleep_pct": [20.0]})
    log_inference(inputs, 21.5, log_path=log_path)
    saved = pd.read_csv(log_path)
    assert len(saved) == 1
    assert saved.loc[0, "predicted_score"] == 21.5
    assert "timestamp" in saved.columns
