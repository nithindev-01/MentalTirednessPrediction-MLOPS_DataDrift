"""Apply the same deterministic domain features to train, test and inference data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN_INPUT = ROOT / "data" / "interim" / "train_split.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
TEST_INPUT = ROOT / "data" / "interim" / "test_split.csv"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"

def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with engineered predictors used by the original model."""
    frame = data.copy()
    required = {"sleep_hours", "deep_sleep_pct", "workload_score", "context_switch_count"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {missing}")
    frame["deep_sleep_hours"] = frame["sleep_hours"] * (frame["deep_sleep_pct"] / 100.0)
    frame["workload_intensity"] = frame["workload_score"] * frame["context_switch_count"]
    return frame

def main():
    for source, destination in ((TRAIN_INPUT, TRAIN_PATH), (TEST_INPUT, TEST_PATH)):
        if not source.exists():
            raise FileNotFoundError(f"Expected preprocessed split: {source}")
        data = pd.read_csv(source)
        engineered = add_features(data)
        destination.parent.mkdir(parents=True, exist_ok=True)
        engineered.to_csv(destination, index=False)
        print(f"Engineered {destination.name}: {engineered.shape[1]} columns")

if __name__ == "__main__":
    main()
