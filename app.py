"""Professional Streamlit dashboard for the Mental Tiredness Regression MLOps project."""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import add_features
from src.monitor_drift import (
    compare_data,
    log_inference,
    INFERENCE_LOG_PATH
)
TARGET = "mental_tiredness_score"
MODEL_PATH = ROOT / "models" / "model.pkl"
LEADERBOARD_PATH = ROOT / "models" / "leaderboard.csv"
MODEL_INFO_PATH = ROOT / "models" / "best_model_info.json"
RAW_DATA_PATH = ROOT / "data" / "raw" / "mental_tiredness.csv"
TRAIN_DATA_PATH = ROOT / "data" / "processed" / "train.csv"
METRICS_PATH = ROOT / "reports" / "metrics.json"

st.set_page_config(
    page_title="MindMetric | Mental Tiredness Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { --ink:#17243a; --muted:#66758b; --blue:#315efb; --teal:#0f9f91; }
.stApp { background:#f5f7fb; color:var(--ink); }
[data-testid="stHeader"] { background:rgba(245,247,251,.92); }
.block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1440px; }
h1,h2,h3 { color:#17243a; letter-spacing:-.025em; }
p, label, [data-testid="stMarkdownContainer"] { color:#34445c; }
.hero {
  padding:2rem 2.2rem; border-radius:20px;
  background:linear-gradient(120deg,#142746 0%,#244c82 58%,#287f88 100%);
  color:white; margin-bottom:1.2rem;
}
.hero h1 { color:white !important; font-size:2.15rem; margin:0 0 .45rem 0; }
.hero p { color:#e4edf8 !important; font-size:1.02rem; max-width:900px; margin:0; }
.hero .eyebrow { color:#b8d5ff; text-transform:uppercase; font-size:.76rem; font-weight:700; letter-spacing:.13em; }
.section-card {
  background:white; border:1px solid #e5eaf2; border-radius:15px;
  padding:1rem 1.15rem; margin:.35rem 0 .8rem 0;
}
.metric-note { color:#718096; font-size:.82rem; }
div[data-testid="stMetric"] {
  background:white; border:1px solid #e5eaf2; padding:14px 16px;
  border-radius:13px; box-shadow:0 2px 8px rgba(20,39,70,.035);
}
div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
  background:#315efb; border:0; color:white; border-radius:10px;
  font-weight:650; padding:.62rem 1.1rem;
}
div.stButton > button[kind="primary"]:hover { background:#244bd3; color:white; }
[data-testid="stTabs"] button { font-weight:650; }
[data-testid="stSidebar"] { background:#eef2f8; }
.small-muted { color:#718096; font-size:.88rem; }
.status-pill { display:inline-block; padding:4px 9px; border-radius:20px; background:#e7f7f1; color:#147d5b; font-size:.78rem; font-weight:700; }
</style>
""", unsafe_allow_html=True)

def load_json(path, default=None):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return default if default is not None else {}
    return default if default is not None else {}

@st.cache_resource
def load_model(path_string, modified):
    return joblib.load(path_string)

@st.cache_data
def load_reference_data(path_string, modified):
    return pd.read_csv(path_string)

def pretty_label(value):
    return value.replace("_", " ").replace("-", " ").title()

def show_header():
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Regression MLOps · Model intelligence</div>
      <h1>🧠 MindMetric — Mental Tiredness Prediction</h1>
      <p>Estimate a mental tiredness score from work patterns, sleep, lifestyle and environmental signals.
      Explore the trained regression models and monitor changes in incoming data from one workspace.</p>
    </div>
    """, unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("The trained model is missing. Run `dvc repro` or `python src/model_building.py` from the project root.")
    st.stop()
if not RAW_DATA_PATH.exists():
    st.error(f"Dataset schema file is missing: {RAW_DATA_PATH}")
    st.stop()

try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    reference_raw = load_reference_data(str(RAW_DATA_PATH), RAW_DATA_PATH.stat().st_mtime_ns)
except Exception as exc:
    st.exception(exc)
    st.stop()

feature_columns = [c for c in reference_raw.columns if c != TARGET]
numeric_features = [c for c in feature_columns if pd.api.types.is_numeric_dtype(reference_raw[c])]
categorical_features = [c for c in feature_columns if c not in numeric_features]
leaderboard = pd.read_csv(LEADERBOARD_PATH) if LEADERBOARD_PATH.exists() else pd.DataFrame()
model_info = load_json(MODEL_INFO_PATH, {})
metrics = load_json(METRICS_PATH, load_json(ROOT / "metrics.json", {}))
best_name = model_info.get("best_model", leaderboard.iloc[0]["Model"] if not leaderboard.empty else "Available model")

with st.sidebar:
    st.markdown("## 🧠 MindMetric")
    st.caption("Mental tiredness regression workspace")
    st.markdown("---")
    st.markdown("**Project workflow**")
    st.markdown("1. Enter work and lifestyle signals\n2. Generate a regression estimate\n3. Compare tuned model candidates\n4. Monitor incoming feature drift")
    st.markdown("---")
    st.markdown("**Champion model**")
    st.markdown(f"### {best_name}")
    if metrics:
        if "rmse" in metrics:
            st.metric("Test RMSE", f"{metrics['rmse']:.3f}")
        if "r2" in metrics:
            st.metric("Test R²", f"{metrics['r2']:.3f}")
    st.caption("Predictions are model estimates, not a medical assessment.")

show_header()
tab_predict, tab_models, tab_drift = st.tabs([
    "🔮  Prediction", "🏆  Models, Ranking & Status", "📊  Data Drifting"
])

# ---------------------------------------------------------------------------
# TAB 1 — Prediction
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Estimate a mental tiredness score")
    st.markdown(
        "MindMetric uses a regression pipeline trained on historical work, lifestyle and environment data. "
        "Provide a representative set of inputs to estimate the target score. The model applies the same "
        "preprocessing and engineered features used during training."
    )
    st.info("This tool is intended for educational and analytical use. It does not diagnose, screen for, or replace professional assessment of any health condition.")
    with st.form("prediction_form"):
        st.markdown("#### Work activity")
        work_fields = [
            "number_of_decisions_made", "context_switch_count", "notifications_received",
            "screen_time_min", "deep_work_min", "task_complexity_avg", "break_frequency",
            "workload_score",
        ]
        cols = st.columns(4)
        values = {}
        for i, name in enumerate([c for c in work_fields if c in feature_columns]):
            series = reference_raw[name].dropna()
            default = float(series.median()) if not series.empty else 0.0
            lo, hi = float(series.min()), float(series.max())
            with cols[i % 4]:
                if pd.api.types.is_integer_dtype(reference_raw[name]):
                    values[name] = st.number_input(pretty_label(name), min_value=int(np.floor(lo)),
                        max_value=int(np.ceil(hi)), value=int(round(default)), step=1, key=f"pred_{name}")
                else:
                    values[name] = st.number_input(pretty_label(name), min_value=float(lo),
                        max_value=float(hi), value=float(default), step=max((hi-lo)/100, 0.1),
                        key=f"pred_{name}")
        st.markdown("#### Health & lifestyle")
        lifestyle_fields = ["sleep_hours", "deep_sleep_pct", "caffeine_mg", "hydration_l", "mood"]
        cols = st.columns(3)
        for i, name in enumerate([c for c in lifestyle_fields if c in feature_columns]):
            with cols[i % 3]:
                if name in categorical_features:
                    options = sorted(reference_raw[name].dropna().astype(str).unique().tolist())
                    mode = reference_raw[name].mode()
                    default = str(mode.iloc[0]) if not mode.empty else options[0]
                    values[name] = st.selectbox(pretty_label(name), options,
                        index=options.index(default) if default in options else 0, key=f"pred_{name}")
                else:
                    series = reference_raw[name].dropna()
                    default = float(series.median())
                    lo, hi = float(series.min()), float(series.max())
                    values[name] = st.number_input(pretty_label(name), min_value=lo, max_value=hi,
                        value=default, step=max((hi-lo)/100, 0.1), key=f"pred_{name}")
        st.markdown("#### Work environment")
        env_fields = ["work_type", "work_environment", "noise_level_db", "temperature_c"]
        cols = st.columns(4)
        for i, name in enumerate([c for c in env_fields if c in feature_columns]):
            with cols[i % 4]:
                if name in categorical_features:
                    options = sorted(reference_raw[name].dropna().astype(str).unique().tolist())
                    mode = reference_raw[name].mode()
                    default = str(mode.iloc[0]) if not mode.empty else options[0]
                    values[name] = st.selectbox(pretty_label(name), options,
                        index=options.index(default) if default in options else 0, key=f"pred_{name}")
                else:
                    series = reference_raw[name].dropna()
                    lo, hi = float(series.min()), float(series.max())
                    values[name] = st.number_input(pretty_label(name), min_value=lo, max_value=hi,
                        value=float(series.median()), step=max((hi-lo)/100, 0.1), key=f"pred_{name}")
        submitted = st.form_submit_button("Generate prediction", type="primary", use_container_width=True)

    if submitted:
        try:
            input_df = pd.DataFrame([{col: values[col] for col in feature_columns}])
            input_df = add_features(input_df)
            prediction = float(model.predict(input_df)[0])
            prediction = max(prediction, 0.0)
            log_inference(pd.DataFrame([{col: values[col] for col in feature_columns}]), prediction)
            st.markdown("### Prediction result")
            c1, c2, c3 = st.columns([1.1, 1, 1])
            with c1:
                st.metric("Estimated mental tiredness score", f"{prediction:.2f}")
            if prediction < 20:
                level, description = "Lower range", "The estimate is toward the lower end of the training score distribution."
            elif prediction < 40:
                level, description = "Mid range", "The estimate is around the middle range of the training score distribution."
            else:
                level, description = "Upper range", "The estimate is toward the upper end of the training score distribution."
            with c2:
                st.metric("Relative score band", level)
            with c3:
                st.metric("Champion model", best_name)
            st.caption(description + " Score bands are descriptive ranges, not clinical thresholds.")

            # Practical, non-clinical suggestions based on the score band and
            # the submitted inputs relative to the training-data distribution.
            suggestions = []
            if prediction < 20:
                suggestions.append((
                    "Maintain your current rhythm",
                    "Your estimate is in the lower range. Continue reviewing your workload, "
                    "rest and break patterns so that this balance remains sustainable."
                ))
            elif prediction < 40:
                suggestions.append((
                    "Build in recovery breaks",
                    "Try scheduling short breaks between demanding tasks and avoid letting "
                    "long focus periods run without recovery time."
                ))
                suggestions.append((
                    "Review your daily workload",
                    "Consider prioritising the most important tasks and reducing unnecessary "
                    "context switching where practical."
                ))
            else:
                suggestions.append((
                    "Prioritise recovery",
                    "Consider creating more space for rest and recovery, and reviewing whether "
                    "your current workload is manageable."
                ))
                suggestions.append((
                    "Reduce avoidable interruptions",
                    "Where possible, group notifications and similar tasks into set periods "
                    "to protect focused work time."
                ))

            # Add input-aware tips only when those fields are present.
            if "sleep_hours" in values:
                sleep_median = float(reference_raw["sleep_hours"].median())
                if float(values["sleep_hours"]) < sleep_median:
                    suggestions.append((
                        "Review your sleep routine",
                        f"Your entered sleep duration is below the dataset median of {sleep_median:.1f} hours. "
                        "If possible, aim for a consistent sleep schedule and adequate rest."
                    ))
            if "break_frequency" in values:
                break_median = float(reference_raw["break_frequency"].median())
                if float(values["break_frequency"]) < break_median:
                    suggestions.append((
                        "Schedule more regular breaks",
                        "Your break-frequency input is below the training-data median. "
                        "Consider adding brief pauses between work sessions."
                    ))
            if "workload_score" in values:
                workload_q75 = float(reference_raw["workload_score"].quantile(0.75))
                if float(values["workload_score"]) >= workload_q75:
                    suggestions.append((
                        "Check workload intensity",
                        "Your workload input is in the upper quarter of the training data. "
                        "If feasible, break large tasks into smaller steps or discuss priorities."
                    ))

            st.markdown("### Suggestions based on this prediction")
            st.caption("These are general wellbeing and work-habit ideas, not medical advice or a diagnosis.")
            for index, (heading, body) in enumerate(suggestions, start=1):
                st.markdown(
                    f"""<div style="background:#ffffff;border:1px solid #dce5f0;
                    border-left:5px solid {'#0f9f91' if prediction < 20 else '#d69e36' if prediction < 40 else '#315efb'};
                    border-radius:12px;padding:14px 17px;margin:9px 0;">
                    <div style="font-weight:700;color:#17243a;margin-bottom:4px;">{index}. {heading}</div>
                    <div style="color:#52627a;line-height:1.55;">{body}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            with st.expander("View the exact input sent to the model"):
                st.dataframe(input_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")

# ---------------------------------------------------------------------------
# TAB 2 — Model leaderboard
# ---------------------------------------------------------------------------
with tab_models:
    st.subheader("Regression model leaderboard")
    st.markdown(
        "The project tunes ten regression algorithms with Optuna. The champion is selected using "
        "the lowest cross-validation RMSE, keeping the held-out test set out of model selection. "
        "Test metrics are displayed for transparent comparison."
    )
    if leaderboard.empty:
        st.warning("No model leaderboard is available yet. Run the model-building stage.")
    else:
        total_models = len(leaderboard)
        best = leaderboard.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Models evaluated", str(total_models))
        c2.metric("Champion", str(best["Model"]))
        c3.metric("Champion CV RMSE", f"{float(best['CV_RMSE']):.3f}")
        c4.metric("Champion test R²", f"{float(best.get('Test_R2', np.nan)):.3f}")
        display = leaderboard.copy()

        # Explain each model using the actual leaderboard metrics. The champion
        # is selected by the lowest cross-validation RMSE, not by test metrics.
        champion_name = str(best["Model"])
        champion_cv_rmse = float(best["CV_RMSE"])
        remarks = []
        for _, model_row in display.iterrows():
            model_name = str(model_row.get("Model", "Model"))
            try:
                model_cv_rmse = float(model_row["CV_RMSE"])
            except (KeyError, TypeError, ValueError):
                model_cv_rmse = np.nan

            if model_name == champion_name:
                remark = (
                    "CHAMPION — Lowest cross-validation RMSE among the evaluated models; "
                    "selected as the best generalisation candidate."
                )
            elif np.isfinite(model_cv_rmse) and np.isfinite(champion_cv_rmse):
                difference = model_cv_rmse - champion_cv_rmse
                percentage = (difference / champion_cv_rmse * 100) if champion_cv_rmse else np.nan
                if difference > 0:
                    if np.isfinite(percentage):
                        remark = (
                            f"Higher CV RMSE than the champion ({percentage:.1f}% higher); "
                            "its cross-validation prediction error was comparatively larger."
                        )
                    else:
                        remark = "Higher CV RMSE than the champion; its cross-validation prediction error was comparatively larger."
                else:
                    remark = (
                        "CV RMSE is tied with the champion; the champion is retained according "
                        "to the leaderboard's existing selection order."
                    )
            else:
                remark = "Not selected as champion; insufficient CV RMSE information for a more specific comparison."
            remarks.append(remark)

        display.insert(0, "Remarks", remarks)
        columns = ["Rank", "Remarks", "Model", "CV_RMSE", "Test_RMSE", "Test_MAE", "Test_MSE", "Test_R2"]
        columns = [c for c in columns if c in display.columns]
        st.markdown("#### Model ranking and performance remarks")
        st.dataframe(
            display[columns].rename(columns={
                "CV_RMSE":"CV RMSE", "Test_RMSE":"Test RMSE", "Test_MAE":"Test MAE",
                "Test_MSE":"Test MSE", "Test_R2":"Test R²"
            }),
            use_container_width=True, hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn(format="%d"),
                "CV RMSE": st.column_config.NumberColumn(format="%.4f"),
                "Test RMSE": st.column_config.NumberColumn(format="%.4f"),
                "Test MAE": st.column_config.NumberColumn(format="%.4f"),
                "Test MSE": st.column_config.NumberColumn(format="%.4f"),
                "Test R²": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        st.markdown("#### Performance comparison")
        metric_choice = st.selectbox("Compare models by", ["CV_RMSE", "Test_RMSE", "Test_MAE", "Test_R2"],
            format_func=lambda x: {"CV_RMSE":"Cross-validation RMSE (lower is better)",
                                   "Test_RMSE":"Test RMSE (lower is better)",
                                   "Test_MAE":"Test MAE (lower is better)",
                                   "Test_R2":"Test R² (higher is better)"}[x])
        chart_data = leaderboard.set_index("Model")[[metric_choice]].sort_values(
            metric_choice, ascending=(metric_choice != "Test_R2"))
        st.bar_chart(chart_data)
        st.markdown("#### Experiment tracking")
        mlruns_dir = ROOT / "mlruns"
        mlflow_state = "Local MLflow run artifacts found" if mlruns_dir.exists() else "No local MLflow artifacts found"
        a, b = st.columns(2)
        a.markdown(f"**MLflow status:** {mlflow_state}")
        b.markdown("**Tracking location:** `./mlruns` (local file store)")
        if model_info:
            with st.expander("Champion hyperparameters"):
                st.json(model_info.get("best_params", {}))
        st.caption("Ranking is based on CV RMSE. Test-set metrics are reported for evaluation, not used to choose the champion.")

# ---------------------------------------------------------------------------
# TAB 3 — Data drift
# ---------------------------------------------------------------------------
with tab_drift:
    st.subheader("Input data drift monitoring")
    st.markdown(
        "Compare a new batch of input records with the model's training reference data. "
        "Numeric features are checked with the two-sample Kolmogorov–Smirnov test; "
        "categorical features use a chi-square test. Multiple-testing p-values are adjusted "
        "with Benjamini–Hochberg."
    )
    if not TRAIN_DATA_PATH.exists():
        st.warning("The processed training reference data is missing. Run the DVC pipeline first.")
    else:
        st.markdown("#### Upload current / production data")
        st.caption("Upload a CSV with the same input columns as the original dataset. The target column is optional and is ignored during drift checks.")
        uploaded = st.file_uploader("Current dataset (CSV)", type=["csv"], key="drift_upload")
        if uploaded is not None:
            try:
                current_data = pd.read_csv(uploaded)
                required = set(feature_columns)
                missing = sorted(required - set(current_data.columns))
                if missing:
                    st.error(f"Uploaded data is missing required columns: {missing}")
                elif len(current_data) < 2:
                    st.error("Upload at least two records to perform statistical drift tests.")
                else:
                    baseline = pd.read_csv(TRAIN_DATA_PATH)
                    summary, details = compare_data(baseline, current_data)
                    st.markdown("#### Drift assessment")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Overall status", "Drift detected" if summary["drift_detected"] else "No significant drift")
                    c2.metric("Features tested", summary["features_tested"])
                    c3.metric("Drifted features", summary["drifted_features"])
                    c4.metric("Current records", summary["current_rows"])
                    if summary["drift_detected"]:
                        st.warning("Statistically significant feature drift was detected. Review the affected features before relying on new predictions.")
                    else:
                        st.success("No statistically significant feature drift was detected at the selected significance level.")
                    st.markdown("#### Feature-level drift results")
                    view = details.rename(columns={
                        "feature":"Feature", "method":"Test", "statistic":"Statistic",
                        "p_value":"P-value", "adjusted_p_value":"Adjusted p-value",
                        "drift_detected":"Drift detected", "reference_count":"Reference N",
                        "current_count":"Current N",
                    })
                    st.dataframe(view, use_container_width=True, hide_index=True,
                        column_config={
                            "Statistic": st.column_config.NumberColumn(format="%.4f"),
                            "P-value": st.column_config.NumberColumn(format="%.5g"),
                            "Adjusted p-value": st.column_config.NumberColumn(format="%.5g"),
                        })
                    st.markdown("#### Feature drift significance")
                    plot = details.set_index("feature")[["adjusted_p_value"]].sort_values("adjusted_p_value")
                    st.bar_chart(plot)
                    st.download_button("Download drift results (CSV)", details.to_csv(index=False).encode("utf-8"),
                        file_name="drift_feature_results.csv", mime="text/csv")
                    report_payload = {"summary": summary, "features": details.replace({np.nan: None}).to_dict(orient="records")}
                    st.download_button("Download drift report (JSON)", json.dumps(report_payload, indent=2, default=str).encode("utf-8"),
                        file_name="drift_report.json", mime="application/json")
            except Exception as exc:
                st.error(f"Drift analysis failed: {exc}")
        else:
            st.info("Upload a current dataset to run drift detection. Each prediction made in this app is also recorded so you can monitor the app's incoming prediction traffic.")
            baseline = pd.read_csv(TRAIN_DATA_PATH)
            st.caption(f"Reference dataset: {len(baseline):,} training records · {len(feature_columns)} original input features.")
            if INFERENCE_LOG_PATH.exists():
                logged = pd.read_csv(INFERENCE_LOG_PATH)
                st.metric("Recorded app predictions", len(logged))
                if len(logged) >= 2 and st.button("Analyze recorded prediction inputs", type="primary"):
                    try:
                        summary, details = compare_data(baseline, logged)
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Overall status", "Drift detected" if summary["drift_detected"] else "No significant drift")
                        c2.metric("Features tested", summary["features_tested"])
                        c3.metric("Drifted features", summary["drifted_features"])
                        if summary["drift_detected"]:
                            st.warning("Input drift detected in recorded app predictions.")
                        else:
                            st.success("No statistically significant drift detected in recorded app predictions.")
                        st.dataframe(details, use_container_width=True, hide_index=True)
                        st.download_button("Download logged drift results", details.to_csv(index=False).encode("utf-8"),
                            file_name="logged_drift_results.csv", mime="text/csv")
                    except Exception as exc:
                        st.error(f"Drift analysis failed: {exc}")
            else:
                st.caption("No app prediction records exist yet. Make a few predictions or upload a current dataset.")
            st.markdown("**Monitoring interpretation**")
            st.markdown("- Adjusted p-value below 0.05: statistically significant distribution change.\n- A drift alert indicates changed input distributions, not necessarily reduced model accuracy.\n- Confirm with labelled outcomes and retrain only after reviewing the data and business context.")
