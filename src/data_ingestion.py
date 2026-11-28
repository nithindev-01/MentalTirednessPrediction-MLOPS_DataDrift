"""Validate and stage the raw mental-tiredness dataset."""
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = ROOT / "params.yaml"
OUTPUT_PATH = ROOT / "data" / "ingested" / "mental_tiredness.csv"
TARGET = "mental_tiredness_score"
REQUIRED_COLUMNS = [
    "number_of_decisions_made", "context_switch_count", "notifications_received",
    "screen_time_min", "deep_work_min", "task_complexity_avg", "caffeine_mg",
    "break_frequency", "sleep_hours", "deep_sleep_pct", "hydration_l", "mood",
    "work_type", "work_environment", "noise_level_db", "temperature_c",
    "workload_score", TARGET,
]

def main():
    with PARAMS_PATH.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    raw_path = ROOT / config["data"]["raw_path"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    data = pd.read_csv(raw_path)
    data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    data = data[REQUIRED_COLUMNS].copy()
    if data.empty:
        raise ValueError("The raw dataset is empty.")
    if data[TARGET].isna().any():
        raise ValueError(f"Target '{TARGET}' contains missing values.")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)
    print(f"Ingestion complete: {data.shape[0]} rows, {data.shape[1]} columns -> {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
