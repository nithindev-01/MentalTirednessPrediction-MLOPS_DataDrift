from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.pkl"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"

def test_champion_model_loads_and_predicts():
    assert MODEL_PATH.exists(), "Run the included pipeline/model setup first."
    assert TRAIN_PATH.exists(), "Processed training data is required."
    model = joblib.load(MODEL_PATH)
    data = pd.read_csv(TRAIN_PATH).drop(columns=["mental_tiredness_score"]).head(5)
    predictions = model.predict(data)
    assert len(predictions) == len(data)
    assert pd.Series(predictions).notna().all()
