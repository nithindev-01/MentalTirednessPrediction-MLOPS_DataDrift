"""Clean the ingested data and create reproducible train/test splits."""
from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "ingested" / "mental_tiredness.csv"
TRAIN_PATH = ROOT / "data" / "interim" / "train_split.csv"
TEST_PATH = ROOT / "data" / "interim" / "test_split.csv"
TARGET = "mental_tiredness_score"

def main():
    with (ROOT / "params.yaml").open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["preprocessing"]
    data = pd.read_csv(INPUT_PATH)
    before = len(data)
    data = data.drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
    print(f"Removed {before - len(data)} duplicate/invalid-target rows.")
    if data.empty:
        raise ValueError("No rows remain after preprocessing.")
    X, y = data.drop(columns=[TARGET]), data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
    )
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train, test = X_train.copy(), X_test.copy()
    train[TARGET], test[TARGET] = y_train, y_test
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    print(f"Train: {train.shape}; test: {test.shape}")

if __name__ == "__main__":
    main()
