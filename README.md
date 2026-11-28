# 🧠 MindMetric — Mental Tiredness Regression MLOps Pipeline & Production System

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-10%20Regressors-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![DVC](https://img.shields.io/badge/DVC-Pipeline%20Versioned-945DD6?style=flat&logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking%20Enabled-0194E2?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Optuna](https://img.shields.io/badge/Optuna-Bayesian%20HPT-2882C7?style=flat)](https://optuna.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![Pytest](https://img.shields.io/badge/Pytest-5%20Tests-0A9EDC?style=flat&logo=pytest&logoColor=white)](https://docs.pytest.org/)

A reproducible, end-to-end Machine Learning Operations (MLOps) system that estimates a **mental tiredness score** from work activity, sleep, lifestyle and environmental signals. The project demonstrates the full ML lifecycle for a **regression** problem: **data versioning, schema-validated ingestion, leakage-aware preprocessing, automated Bayesian hyperparameter search across 10 regressors, CV-based champion selection, held-out test evaluation, containerized serving, and statistical input-drift monitoring**.

> **Responsible use:** Model outputs are statistical estimates for educational and analytical use. They are **not** a medical diagnosis, screening result, or substitute for professional advice.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline["1. DVC Data & Feature Pipeline"]
        Raw["data/raw/mental_tiredness.csv<br/>(15,000 rows, DVC-tracked)"] --> Ingest["src/data_ingestion.py<br/>(Schema Validation)"]
        Ingest --> Ingested["data/ingested/mental_tiredness.csv"]
        Ingested --> Preprocess["src/data_preprocessing.py<br/>(Dedup + 80/20 Split)"]
        Preprocess --> Interim["data/interim/train_split.csv<br/>data/interim/test_split.csv"]
        Interim --> Features["src/feature_engineering.py<br/>(deep_sleep_hours, workload_intensity)"]
        Features --> Processed["data/processed/train.csv<br/>data/processed/test.csv"]
    end

    subgraph Model_Governance["2. Training & Automated Champion Selection"]
        Processed --> HPT["src/model_building.py<br/>(Optuna TPE across 10 Regressors)"]
        HPT --> CV["5-Fold CV RMSE<br/>(3-Fold for SVR)"]
        CV --> MLflow["MLflow Tracking<br/>(1 Experiment per Algorithm)"]
        CV --> Selection["Champion = Lowest CV RMSE<br/>(Test Set Not Used for Selection)"]
        Selection --> Champion["models/model.pkl<br/>(Active Champion: Lasso)"]
        Selection --> Board["models/leaderboard.csv<br/>models/best_model_info.json"]
    end

    subgraph Evaluation["3. Final Model Evaluation"]
        Champion --> Eval["src/model_evaluation.py"]
        Processed -.->|test.csv| Eval
        Eval --> Metrics["reports/metrics.json<br/>(RMSE, MAE, R², MedAE, Max Error)"]
    end

    subgraph Serving_Monitoring["4. Serving & Production Monitoring"]
        Champion --> App["app.py (Streamlit Web App)"]
        App --> Logs["data/monitoring/inference_logs.csv<br/>(timestamp + inputs + predicted_score)"]
        Logs --> Drift["src/monitor_drift.py<br/>(KS + Chi-square, Benjamini-Hochberg)"]
        Upload["Uploaded Production CSV"] --> Drift
        Drift --> DriftReports["reports/drift_report.json<br/>reports/drift_feature_results.csv<br/>reports/drift_alert.md"]
    end

    subgraph Packaging["5. Containerization"]
        App --> Docker["Dockerfile<br/>(python:3.11-slim + Healthcheck)"]
    end
```

---

## 📁 Repository Directory Structure

```text
├── .dvc/                                   # DVC internal configuration
├── data/
│   ├── raw/                                # Source dataset (mental_tiredness.csv + .dvc pointer)
│   ├── ingested/                           # Schema-validated copy of the raw data
│   ├── interim/                            # Clean 80/20 train/test split (pre-engineering)
│   ├── processed/                          # Engineered train/test data used for modelling
│   └── monitoring/                         # Append-only production inference logs
├── models/                                 # Champion model and benchmark artifacts
│   ├── model.pkl                           # Active champion pipeline (Lasso)
│   ├── leaderboard.csv                     # CV + test metrics for all 10 tuned models
│   └── best_model_info.json                # Champion name and best hyperparameters
├── reports/                                # Generated evaluation and monitoring reports
│   ├── metrics.json                        # Final held-out test metrics (tracked by DVC)
│   ├── drift_report.json                   # Structured per-feature drift statistics
│   ├── drift_feature_results.csv           # Per-feature drift results (tabular)
│   └── drift_alert.md                      # Auto-generated Markdown drift summary
├── mlruns/                                 # Local MLflow run history (git-ignored)
├── src/                                    # Modular pipeline source code
│   ├── data_ingestion.py                   # Validates required columns and target, stages raw data
│   ├── data_preprocessing.py               # Deduplication and seeded train/test split
│   ├── feature_engineering.py              # Domain features shared by training and inference
│   ├── model_building.py                   # Optuna HPT, CV, MLflow logging, champion selection
│   ├── model_evaluation.py                 # Independent evaluation on the held-out test set
│   └── monitor_drift.py                    # Inference logging and statistical drift detection
├── tests/                                  # Automated test suite (pytest)
│   ├── test_data.py                        # Dataset schema and feature-engineering checks
│   ├── test_model.py                       # Model loading and inference checks
│   └── test_monitoring.py                  # Drift detection and inference-logging checks
├── .dockerignore                           # Docker build context exclusions
├── .dvcignore                              # DVC tracking exclusions
├── .gitignore                              # Git exclusions (MLflow store, DVC cache, intermediates)
├── app.py                                  # Multi-tab Streamlit application
├── Dockerfile                              # Production container definition
├── dvc.lock                                # Cryptographic manifest of DVC stage executions
├── dvc.yaml                                # Declarative DVC pipeline definition
├── metrics.json                            # Legacy copy of final metrics (backward compatibility)
├── params.yaml                             # Centralized configuration parameters
├── requirements-dvc.txt                    # DVC dependency
└── requirements.txt                        # Pinned training and serving dependencies
```

---

## 📊 Dataset & Feature Engineering

| Property                | Value                                                             |
| ----------------------- | ----------------------------------------------------------------- |
| **Task**                | Regression                                                        |
| **Target**              | `mental_tiredness_score` (continuous; mean ≈ 25.2, max ≈ 76.7)    |
| **Rows**                | 15,000 raw → 12,000 train / 3,000 test (80/20, `random_state=42`) |
| **Raw features**        | 17 (14 numeric, 3 categorical)                                    |
| **Engineered features** | 2 → **19 model inputs**                                           |

**Input signal groups**

| Group                    | Features                                                                                                                                                                     |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 💼 Work activity         | `number_of_decisions_made`, `context_switch_count`, `notifications_received`, `screen_time_min`, `deep_work_min`, `task_complexity_avg`, `workload_score`, `break_frequency` |
| 😴 Sleep & lifestyle     | `sleep_hours`, `deep_sleep_pct`, `caffeine_mg`, `hydration_l`                                                                                                                |
| 🌍 Environment & context | `noise_level_db`, `temperature_c`, `work_type`, `work_environment`, `mood`                                                                                                   |

**Engineered predictors** (defined once in `src/feature_engineering.py` and reused by training, the Streamlit app and drift monitoring, so there is no train/serve skew):

- `deep_sleep_hours = sleep_hours × deep_sleep_pct / 100`
- `workload_intensity = workload_score × context_switch_count`

---

## ⚡ Core MLOps Pillars in this Project

### 1. Data & Pipeline Versioning (DVC)

The 5-stage pipeline is declared in `dvc.yaml`: `data_ingestion → data_preprocessing → feature_engineering → model_building → model_evaluation`. The raw dataset is tracked via `data/raw/mental_tiredness.csv.dvc`, and `dvc.lock` records the hash of every dependency and output.

```bash
dvc repro
```

If code, data or parameters haven't changed, stages are skipped via hash matching.

### 2. Multi-Model Competition & Champion Selection

`src/model_building.py` runs Bayesian Optimization (Optuna `TPESampler`, `seed=42`, **20 trials per algorithm**) across **10 regression architectures**:

- **Linear:** Ridge, Lasso, ElasticNet
- **Kernel / Instance-based:** SVR, K-Nearest Neighbors
- **Tree-based:** Decision Tree, Random Forest, Extra Trees
- **Boosting:** Gradient Boosting, Histogram Gradient Boosting

Every candidate is a full scikit-learn `Pipeline`: `ColumnTransformer` (median-imputed + scaled numerics, mode-imputed + one-hot categoricals) → `PolynomialFeatures` (degree 1–2 for the linear models) → regressor. The scaler type (`standard` vs `minmax`) is itself tuned.

**Selection rules**

1. **Objective:** minimise mean cross-validated RMSE (5-fold `KFold`; 3-fold for the slower SVR).
2. **Champion:** the model with the **lowest CV RMSE** is serialized to `models/model.pkl`.
3. **No test leakage:** the 3,000-row test split is used only to _report_ metrics, never to _choose_ the winner.

**Current champion: Lasso** (`scaler=standard`, `alpha≈0.0042`, `poly_degree=1`)

| Metric                | Value     |
| --------------------- | --------- |
| CV RMSE               | `5.965`   |
| **Test RMSE**         | `5.858`   |
| **Test MAE**          | `4.661`   |
| **Test R²**           | `0.770`   |
| Median Absolute Error | `3.870`   |
| Max Error             | `22.009`  |
| Model Size            | `~5.9 KB` |

#### 🏆 Model Leaderboard (ranked by CV RMSE)

| Rank | Model                | CV RMSE | Test RMSE | Test MAE | Test R² | Size (KB) |
| :--: | -------------------- | ------: | --------: | -------: | ------: | --------: |
| 🥇 1 | **Lasso**            |  5.9646 |    5.8585 |   4.6613 |  0.7697 |       5.9 |
|  2   | ElasticNet           |  5.9648 |    5.8582 |   4.6613 |  0.7697 |       6.3 |
|  3   | Ridge                |  5.9649 |    5.8579 |   4.6608 |  0.7697 |       6.2 |
|  4   | SVR                  |  5.9753 |    5.8614 |   4.6655 |  0.7695 |     2,466 |
|  5   | GradientBoosting     |  6.1254 |    6.0054 |   4.7757 |  0.7580 |       897 |
|  6   | HistGradientBoosting |  6.2774 |    6.1757 |   4.9220 |  0.7441 |       812 |
|  7   | ExtraTrees           |  7.1024 |    6.9863 |   5.5857 |  0.6725 |    95,786 |
|  8   | RandomForest         |  7.1192 |    7.0110 |   5.6042 |  0.6702 |    37,340 |
|  9   | KNN                  |  7.6507 |    7.5482 |   6.0700 |  0.6177 |     2,537 |
|  10  | DecisionTree         |  9.0497 |    9.0315 |   7.1771 |  0.4526 |        50 |

> **Reading the results:** the top four models are separated by only ~0.01 RMSE, and the three regularised linear models are essentially tied. This suggests the signal in this dataset is largely linear, so the simplest, smallest model wins without sacrificing accuracy. Linear models also show a slightly _negative_ train→test RMSE gap, indicating no overfitting, while KNN (train RMSE ≈ 0) and the large tree ensembles overfit more.

### 3. Experiment Tracking (MLflow)

Each algorithm logs to **its own MLflow experiment** (one run per algorithm), recording:

- Best hyperparameters and the full Optuna trial-history CSV (`trial_cv_rmse` per step)
- Train and test metrics (RMSE, MAE, MSE, R², Adj. R², MedAE, explained variance, max error)
- RMSE gap (overfitting indicator), HPT time, fit time, predict time and model size
- Actual-vs-predicted and residual diagnostic plots
- The fitted pipeline as a model artifact

### 4. Final Evaluation

`src/model_evaluation.py` loads `models/model.pkl`, scores it on `data/processed/test.csv`, and writes `reports/metrics.json` (a DVC-tracked metric file, also mirrored to the root `metrics.json` for backward compatibility).

### 5. Production Monitoring & Data Drift Detection

In `app.py`, every prediction is appended to `data/monitoring/inference_logs.csv` (UTC `timestamp`, the 17 original input features, and `predicted_score`).

`src/monitor_drift.py` compares incoming data against the training reference (`data/processed/train.csv`):

| Feature type     | Test                                                            |
| ---------------- | --------------------------------------------------------------- |
| Numeric          | Two-sample **Kolmogorov–Smirnov**                               |
| Categorical      | **Chi-square** test of independence                             |
| Multiple testing | **Benjamini–Hochberg** adjustment across all features, α = 0.05 |

The target column is excluded, and engineered features are recomputed automatically if the incoming data only has the raw inputs. Each run writes `reports/drift_report.json`, `reports/drift_feature_results.csv` and a human-readable `reports/drift_alert.md`.

> **Interpretation note:** drift flags a _change in input distribution_; it does not by itself prove that model accuracy has dropped. Drift tests on very small batches (for example the handful of demo predictions in the bundled log) are statistically fragile, so treat those results as a demonstration of the mechanism rather than a production verdict.

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Python Virtual Environment

```bash
git clone https://github.com/<your-username>/ML_Mental_Tiredness_Deployment.git
cd ML_Mental_Tiredness_Deployment

# Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# Install pinned runtime/training dependencies, then DVC
pip install -r requirements.txt
pip install -r requirements-dvc.txt
```

> If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### 2. Run the Full DVC Pipeline

Reproduce data preparation, 10-model tuning, champion selection and evaluation:

```bash
dvc repro
```

Run a single stage (and its dependencies):

```bash
dvc repro model_building
```

Inspect tracked metrics:

```bash
dvc metrics show
```

> ⏱️ **Runtime:** `model_building` tunes 10 algorithms × 20 trials with cross-validation and can take a while depending on your CPU. For a quick smoke test, temporarily lower `train.n_trials` in `params.yaml` to 1–2, then restore it.

### 3. Explore Experiments in MLflow

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) to compare runs, trial histories and diagnostic plots.

### 4. Run the Automated Test Suite

```bash
python -m pytest -q
```

The 5 tests cover dataset schema, feature engineering, champion-model loading/inference, drift detection on mixed numeric/categorical data, and inference logging.

### 5. Run Data Drift Analysis

Compare a CSV of current/production inputs against the training reference:

```bash
python src/monitor_drift.py --current path/to/current_data.csv
```

Optional flags: `--reference <csv>` (default `data/processed/train.csv`) and `--alpha <float>` (default `0.05`). Open `reports/drift_alert.md` for the summary or `reports/drift_feature_results.csv` for per-feature statistics.

### 6. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). The app has three tabs:

- **🔮 Prediction:** a form generated from the dataset schema; applies the same feature engineering as training and returns the estimated score, a descriptive range band (lower / mid / upper) and practical, non-clinical suggestions.
- **🏆 Models, Ranking & Status:** the full 10-model leaderboard, a selectable comparison chart (CV RMSE, Test RMSE, Test MAE, Test R²), champion hyperparameters and MLflow artifact availability.
- **📊 Data Drifting:** upload a production CSV, or analyze the app's own logged predictions, then download the drift results as CSV/JSON.

---

## ⚙️ Configuration (`params.yaml`)

```yaml
data:
  raw_path: data/raw/mental_tiredness.csv

preprocessing:
  test_size: 0.2
  random_state: 42

train:
  n_trials: 20 # Optuna trials per algorithm
  cv_folds: 5 # SVR uses 3 folds for speed
  random_state: 42
```

Changing any value invalidates the dependent DVC stages, so `dvc repro` rebuilds only what is affected.

---

## 🐳 Docker Deployment

The image is built on `python:3.11-slim`, installs the pinned `requirements.txt`, bundles the trained model, reference data and reports, and includes a built-in healthcheck against Streamlit's `_stcore/health` endpoint. MLflow history (`mlruns/`, `mlflow.db`) is excluded to keep the image small; training and tracking run on the host.

```bash
# Build the Docker image
docker build -t mindmetric-regression .

# Run the container
docker run -d -p 8501:8501 --name mindmetric-app mindmetric-regression

# Check container health
docker ps
```

Visit [http://localhost:8501](http://localhost:8501). To persist inference logs or drift reports from the container, mount a host directory or volume (for example `-v $(pwd)/data/monitoring:/app/data/monitoring`).

---

## ☁️ Cloud Deployment Options

1. **Cloud Storage as DVC Remote:** the project does not assume any machine-specific remote. Configure one, then push/pull data:
   ```bash
   dvc remote add -d storage s3://your-mlops-bucket/dvcstore   # or a local/other remote
   dvc push
   ```
   Never commit cloud credentials; use environment variables or your provider's credential mechanism.
2. **Managed Container Hosting (e.g., AWS App Runner / ECS):** deploy the Docker image from a container registry with managed HTTPS and load balancing.
3. **Single VM (e.g., AWS EC2 free-tier eligible instance):** run the container directly on a small virtual machine.

---

## 🔁 Reproducibility Notes

- Fixed seeds (`random_state=42`) are used for the split, CV folds, Optuna sampler and model randomness.
- Serialized models were produced with **scikit-learn 1.9.1**; the recorded environment uses MLflow 3.18.0, NumPy 2.4.6, pandas 3.1.1 and SciPy 1.17.1. These are pinned in `requirements.txt` to reduce pickle-compatibility risk.
- The bundled `models/model.pkl` and `models/leaderboard.csv` let the app start immediately without re-running the expensive Optuna search.

---

## 📜 License

This project is open-source and available under the MIT License.
