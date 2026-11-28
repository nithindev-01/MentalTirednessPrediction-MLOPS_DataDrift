"""
Data drift monitoring for the MindMetric mental-tiredness regression project.

Compares a reference training dataset with current/production input data.
Numeric features are checked with the two-sample Kolmogorov-Smirnov test;
categorical features are checked with the chi-square test. P-values are
adjusted across features using the Benjamini-Hochberg procedure.

Run from the project root:
    python src/monitor_drift.py --current path/to/current_data.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

# Project paths are resolved from this file, not from the shell's working folder.
ROOT = Path(__file__).resolve().parents[1]
TARGET = "mental_tiredness_score"
REFERENCE_PATH = ROOT / "data" / "processed" / "train.csv"
REPORT_DIR = ROOT / "reports"
INFERENCE_LOG_PATH = ROOT / "data" / "monitoring" / "inference_logs.csv"
ALPHA = 0.05


def log_inference(
    input_df: pd.DataFrame,
    prediction: float,
    log_path: Path = INFERENCE_LOG_PATH,
) -> None:
    """Append one prediction and its original input features to a CSV log."""
    if input_df.empty:
        raise ValueError("Cannot log an empty prediction input.")

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    row = input_df.copy()
    row.insert(0, "timestamp", datetime.now(timezone.utc).isoformat())
    row["predicted_score"] = float(prediction)

    write_header = not log_path.exists() or log_path.stat().st_size == 0
    row.to_csv(log_path, mode="a", header=write_header, index=False)


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names and add the same engineered features used in training.

    The original feature-engineering module is reused; no alternate regression
    transformations are introduced here.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    frame = data.copy()
    frame.columns = (
        frame.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    engineered_columns = {"deep_sleep_hours", "workload_intensity"}
    original_inputs = {
        "sleep_hours",
        "deep_sleep_pct",
        "workload_score",
        "context_switch_count",
    }

    if engineered_columns.issubset(frame.columns):
        return frame

    if original_inputs.issubset(frame.columns):
        # Import from the project's existing feature-engineering module.
        try:
            from src.feature_engineering import add_features
        except ImportError:
            # Supports direct execution with src/ on sys.path.
            from feature_engineering import add_features

        return add_features(frame)

    return frame


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values in their original order."""
    p_values = np.asarray(p_values, dtype=float)

    if p_values.ndim != 1:
        raise ValueError("p_values must be a one-dimensional array.")
    if np.any(~np.isfinite(p_values)) or np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("All p-values must be finite and between 0 and 1.")
    if len(p_values) == 0:
        return np.array([], dtype=float)

    order = np.argsort(p_values)
    sorted_p = p_values[order]
    count = len(sorted_p)

    adjusted_sorted = sorted_p * count / np.arange(1, count + 1)
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def compare_data(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    alpha: float = ALPHA,
) -> tuple[dict, pd.DataFrame]:
    """
    Compare shared input features in reference and current datasets.

    The regression target is excluded from drift checks. Returns:
        summary: overall drift status and row/feature counts.
        details: per-feature test statistics, p-values and drift flags.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    reference = prepare_features(reference)
    current = prepare_features(current)

    reference = reference.drop(columns=[TARGET], errors="ignore")
    current = current.drop(columns=[TARGET], errors="ignore")

    common_columns = [column for column in reference.columns if column in current.columns]
    if not common_columns:
        raise ValueError(
            "Reference and current datasets have no shared input feature columns."
        )

    rows = []

    for column in common_columns:
        ref_values = reference[column].dropna()
        cur_values = current[column].dropna()

        # A statistical comparison requires at least two observations per group.
        if len(ref_values) < 2 or len(cur_values) < 2:
            continue

        is_numeric = (
            pd.api.types.is_numeric_dtype(ref_values)
            and pd.api.types.is_numeric_dtype(cur_values)
        )

        if is_numeric:
            statistic, p_value = ks_2samp(
                ref_values.astype(float),
                cur_values.astype(float),
            )
            method = "Kolmogorov-Smirnov"
            ref_mean = float(ref_values.mean())
            cur_mean = float(cur_values.mean())
            ref_std = float(ref_values.std())
            cur_std = float(cur_values.std())
        else:
            ref_strings = ref_values.astype(str)
            cur_strings = cur_values.astype(str)
            categories = sorted(set(ref_strings.unique()) | set(cur_strings.unique()))

            ref_counts = ref_strings.value_counts().reindex(categories, fill_value=0)
            cur_counts = cur_strings.value_counts().reindex(categories, fill_value=0)
            observed = np.vstack([ref_counts.to_numpy(), cur_counts.to_numpy()])

            if observed.shape[1] < 2:
                statistic, p_value = 0.0, 1.0
            else:
                statistic, p_value, _, _ = chi2_contingency(observed)

            method = "Chi-square"
            ref_mean = cur_mean = ref_std = cur_std = None

        rows.append(
            {
                "feature": column,
                "method": method,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "reference_count": int(len(ref_values)),
                "current_count": int(len(cur_values)),
                "reference_mean": ref_mean,
                "current_mean": cur_mean,
                "reference_std": ref_std,
                "current_std": cur_std,
            }
        )

    if not rows:
        raise ValueError(
            "No shared features had at least two non-null observations in both datasets."
        )

    details = pd.DataFrame(rows)
    details["adjusted_p_value"] = _benjamini_hochberg(
        details["p_value"].to_numpy()
    )
    details["drift_detected"] = details["adjusted_p_value"] < alpha
    details = details.sort_values(
        ["drift_detected", "adjusted_p_value"],
        ascending=[False, True],
    ).reset_index(drop=True)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "features_tested": int(len(details)),
        "drifted_features": int(details["drift_detected"].sum()),
        "drift_detected": bool(details["drift_detected"].any()),
        "significance_level": float(alpha),
        "method_note": (
            "Numeric features: two-sample Kolmogorov-Smirnov test. "
            "Categorical features: chi-square test. "
            "P-values adjusted using Benjamini-Hochberg."
        ),
    }

    return summary, details


def write_report(
    summary: dict,
    details: pd.DataFrame,
    report_dir: Path = REPORT_DIR,
) -> None:
    """Write JSON, CSV and Markdown drift reports."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    report_payload = {
        "summary": summary,
        "features": details.replace({np.nan: None}).to_dict(orient="records"),
    }

    (report_dir / "drift_report.json").write_text(
        json.dumps(report_payload, indent=2, default=str),
        encoding="utf-8",
    )
    details.to_csv(report_dir / "drift_feature_results.csv", index=False)

    status = (
        "DRIFT DETECTED"
        if summary["drift_detected"]
        else "NO SIGNIFICANT DRIFT DETECTED"
    )
    alert_text = (
        f"# Data drift status: {status}\n\n"
        f"- Generated: {summary['generated_at']}\n"
        f"- Reference rows: {summary['reference_rows']}\n"
        f"- Current rows: {summary['current_rows']}\n"
        f"- Features tested: {summary['features_tested']}\n"
        f"- Drifted features: {summary['drifted_features']}\n"
        f"- Significance level: {summary['significance_level']}\n\n"
        f"{summary['method_note']}\n"
    )
    (report_dir / "drift_alert.md").write_text(alert_text, encoding="utf-8")


def run_drift(
    current_path: Path,
    reference_path: Path = REFERENCE_PATH,
    report_dir: Path = REPORT_DIR,
    alpha: float = ALPHA,
) -> tuple[dict, pd.DataFrame]:
    """Load both CSV files, run drift checks, save reports and return results."""
    current_path = Path(current_path)
    reference_path = Path(reference_path)

    if not current_path.is_absolute():
        current_path = ROOT / current_path
    if not reference_path.is_absolute():
        reference_path = ROOT / reference_path

    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference training data not found: {reference_path}. "
            "Run `dvc repro` first."
        )
    if not current_path.exists():
        raise FileNotFoundError(f"Current data file not found: {current_path}")

    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path)

    summary, details = compare_data(reference_df, current_df, alpha=alpha)
    write_report(summary, details, report_dir=report_dir)
    return summary, details


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monitor input-feature drift against the regression training data."
    )
    parser.add_argument(
        "--current",
        required=True,
        help="Path to a CSV containing current/production input observations.",
    )
    parser.add_argument(
        "--reference",
        default=str(REFERENCE_PATH),
        help=f"Reference training CSV (default: {REFERENCE_PATH}).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA,
        help="Significance threshold after multiple-testing adjustment (default: 0.05).",
    )
    args = parser.parse_args()

    summary, _ = run_drift(
        current_path=Path(args.current),
        reference_path=Path(args.reference),
        alpha=args.alpha,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
