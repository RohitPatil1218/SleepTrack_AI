# Personalized Sleep Forecasting Using Multi-Model Machine Learning

> **A software-based system for individualized sleep-quality prediction and sleep-disorder classification using existing sleep-health datasets.**

---

## 🎓 Academic Project Overview

* **Degree / Course:** B.Tech Computer Science & Engineering (Mega Project)
* **Academic Year:** 2026 – 2027
* **Department:** Department of Computer Science & Engineering
* **College:** KIT College Of Engineering Kolhapur
* **Project Guide:** Mrs. Yogita Narule

### 👥 Project Team Members
| No. | Student Name | PRN / Roll Number |
|:---:|:---|:---:|
| 1 | **Aniket Mane** | `2324000229` |
| 2 | **Rohit Patil** | `2324000364` |
| 3 | **Ajinkya Govekar** | `2324000446` |
| 4 | **Pranav Mane** | `2324000771` |

---

## 📌 Problem Statement & Research Gap

### Problem Statement
Existing sleep analysis approaches largely rely on generic or population-level assessments, and often fail to translate lifestyle, physiological, and behavioral data into individualized, explainable predictions of sleep quality and sleep-related outcomes.

### Research Gap
Existing studies in literature address sleep-quality prediction, sleep-disorder analysis, regression, explainability, or personalized forecasting in silos. This project unifies:
1. Multi-class sleep disorder classification (`No Disorder`, `Insomnia`, `Sleep Apnea`).
2. Continuous individual sleep-quality score regression.
3. Unsupervised K-Means behavioral/lifestyle cohort profiling.
4. Rigorous comparative benchmarking across 8 distinct machine learning algorithms.
5. SHAP (SHapley Additive exPlanations) for local (per-user) and global interpretability.
6. Tailored clinical and lifestyle intervention recommendations based on root-cause drivers.

---

## 🏗️ System Architecture & Workflow

```text
+-----------------------------------------------------------------------------------+
|                        1. DATA PREPROCESSING & BALANCING                          |
|  Sleep Health & Lifestyle Dataset (374 instances, 13 features)                    |
|  Cleaning -> Missing Value Imputation -> Systolic/Diastolic BP -> SMOTE           |
+-----------------------------------------------------------------------------------+
                                         |
     +-----------------------------------+-----------------------------------+
     |                                   |                                   |
     v                                   v                                   v
+-------------------------+ +-------------------------+ +-------------------------+
| MODULE 1: CLASSIFICATION| |  MODULE 2: REGRESSION   | |   MODULE 3: PROFILING   |
| • Random Forest         | | • Random Forest Reg     | | • K-Means Clustering    |
| • XGBoost               | | • XGBoost Regressor     | | • Elbow & Silhouette    |
| • LightGBM              | | • Ridge Regression      | | • Lifestyle Persona     |
| • ANN / MLP             | | • ElasticNet Regression | |   Generation            |
+-------------------------+ +-------------------------+ +-------------------------+
     |                                   |                                   |
     +-----------------------------------+-----------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                     MODULE 4: SHAP EXPLAINABILITY ENGINE                          |
|  Computes local feature contribution values (Shapley values) for each prediction   |
|  Reveals whether high BP, low activity, or stress drove disorder risk / quality   |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                     MODULE 5: PERSONALIZED INTERVENTION OUTPUT                    |
|  Synthesizes Disorder Class + Sleep Quality Score + Cohort Persona + SHAP Drivers |
|  Outputs prioritized lifestyle interventions & clinical consultation alerts        |
+-----------------------------------------------------------------------------------+
```

---

## 📊 Benchmarking & Experimental Results

Evaluated on the benchmark **Sleep Health and Lifestyle Dataset** (374 instances, 15 engineered features, 80/20 stratified split):

### 1. Sleep Disorder Classification Suite
| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | F1-Score (Weighted) | ROC-AUC (Macro) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost (HistGradientBoosting)** | **93.33%** | **0.9028** | **0.9342** | **0.9168** | **0.9348** | **0.9773** |
| **ANN / MLP (Neural Network)** | **93.33%** | 0.8983 | 0.9196 | 0.9082 | 0.9347 | **0.9937** |
| **Random Forest** | **93.33%** | 0.8967 | 0.9077 | 0.9007 | 0.9338 | 0.9809 |
| **LightGBM** | 89.33% | 0.8431 | 0.8703 | 0.8550 | 0.8965 | 0.9663 |

*Best Classification Model:* **XGBoost / Random Forest** with >93% accuracy and >0.98 ROC-AUC.

### 2. Sleep Quality Regression Suite
| Model | MAE | MSE | RMSE | R² Score |
|:---|:---:|:---:|:---:|:---:|
| **Random Forest Regressor** | **0.0420** | **0.0189** | **0.1373** | **0.9875** |
| **XGBoost Regressor** | 0.0591 | 0.0224 | 0.1496 | 0.9852 |
| **Ridge Regression** | 0.1241 | 0.0420 | 0.2050 | 0.9721 |
| **ElasticNet Regression** | 0.2791 | 0.1284 | 0.3583 | 0.9149 |

*Best Regression Model:* **Random Forest Regressor** with $R^2 = 0.9875$ and $RMSE = 0.1373$.

### 3. K-Means User Cohorts
* **Optimal Clusters:** $k = 3$ (Silhouette Score: **0.3349**)
  - **Cohort #0 (Optimal Healthy Sleepers):** Average 7.9 hrs sleep, 3.4/10 stress, 9,200 steps, normal blood pressure (118/76 mmHg). Risk: *Low*.
  - **Cohort #1 (Sedentary / Moderate-Tension Cohort):** Average 6.9 hrs sleep, 5.2/10 stress, 6,100 steps. Risk: *Moderate*.
  - **Cohort #2 (High-Stress Sleep-Deprived Cohort):** Average 6.4 hrs sleep, 7.1/10 stress, 5,500 steps, elevated BP (134/88 mmHg). Risk: *High*.

---

## 📚 Literature Review Papers Mapped

| No. | Author & Year | Journal / Source | Key Methodology | Outcome | Project Module |
|:---:|:---|:---|:---|:---|:---|
| 1 | M. U. Bhatti et al. (2025) | J. Computing & Biomedical Informatics | SVM, KNN, RF, LogReg, DT, GradBoost | Random Forest best (Acc 98.67%) | Classification Suite |
| 2 | Y. Tong et al. (2025) | Nature & Science of Sleep | LightGBM, SVM, RF, 5-fold CV, SHAP | LightGBM AUC 0.910; validated predictors | LightGBM & SHAP |
| 3 | L.-E. Cucu et al. (2026) | Medical Sciences (MDPI) | SVR, RF, XGBoost Regression, SHAP | XGBoost best ($R^2$ 0.451, MAE 1.956) | Sleep Quality Regression |
| 4 | Y. Xie et al. (2025) | Frontiers in Psychology | PLS Regression, XGBoost, SHAP | Revealed non-linear lifestyle relationships | Regression & Explainability |
| 5 | M. A. Anik et al. (2026) | arXiv | XGBoost, LightGBM, RF, MLP, SHAP | XGBoost Acc 0.9366; used for SHAP intervention | SHAP Intervention Engine |
| 6 | X. Wang et al. (2025) | arXiv | AdaST-Sleep spatiotemporal NN | Context on longitudinal multi-day forecasting | Literature Context |
| 7 | A. A. Huang et al. (2023) | PLOS ONE | XGBoost, feature selection, SHAP | Identified key risk factors for insomnia | Insomnia Risk Analysis |

---

## 💻 Installation & Execution Guide

### 1. Prerequisites
* Python 3.10+ (tested on Python 3.12 / 3.13 / 3.15)
* Git

### 2. Setup Environment
```bash
# Clone or navigate to the project directory
cd personalized-sleep-forecasting

# Install dependencies
pip install -r requirements.txt
```

### 3. Run Training & Verification Pipeline (CLI)
```bash
python run_pipeline.py
```
This script automatically:
1. Loads and preprocesses the dataset.
2. Trains all 4 classification models and evaluates metrics.
3. Trains all 4 regression models and evaluates metrics.
4. Fits K-Means clustering and extracts lifestyle personas.
5. Fits SHAP explainers.
6. Serializes trained models to `models/` directory.
7. Executes a sample individual prediction with SHAP explanations.

### 4. Run Unit Tests
```bash
python test_system.py
```
Focused tests for the simulator and input-support checks:
```bash
python -m unittest discover -s tests -p "test_reliability.py"
```

### 5. Launch Interactive Web Dashboard (Streamlit)
```bash
python -m streamlit run app.py
```
The web dashboard opens at `http://localhost:8501` featuring:
* **Personalized Predictor & SHAP:** Existing user forecast, lifestyle cohort, recommendations, and daily tracking.
* **Sleep What-If Simulator:** Compare the current profile against multiple saved hypothetical profiles, including predicted-score changes and class model outputs.
* **Prediction Reliability:** Check inputs against the observed training ranges and categories and review the existing saved holdout metrics.
* **Patient and Admin Portals:** Existing patient history, population analytics, model benchmarks, dataset view, and account management.

---

## 🐳 Docker Setup & Container Connectivity

This project provides complete Docker containerization with automated multi-container orchestration via **Docker Compose**, connecting the Streamlit web dashboard to a production-grade **PostgreSQL 16** database.

### 🌟 Quick Start with Docker (Recommended)

#### Option A: One-Click Launch on Windows
Double-click `launch_docker.bat` in the project root. It automatically checks Docker status, builds and starts the containers, waits for health checks, and opens your default browser at `http://localhost:8501`.

#### Option B: Docker Compose (Cross-Platform)
```bash
# Build and start both PostgreSQL and the Streamlit App
docker-compose up --build

# Run in background (detached mode)
docker-compose up -d --build
```
Once started:
* **Interactive Dashboard:** [`http://localhost:8501`](http://localhost:8501)
* **PostgreSQL Database:** `localhost:5432` (`sleep_health_db`, user: `postgres`, password: `postgres`)
* **Live Logs:** `docker-compose logs -f`
* **Stop Containers:** `docker-compose down`

---

### 🗄️ Container Architecture & Connectivity

```text
+---------------------------------------------------------------------------------+
|                                HOST MACHINE                                     |
|                                                                                 |
|  Browser: http://localhost:8501                   DB Client: localhost:5432     |
+------------------------|---------------------------------------|----------------+
                         |                                       |
                   (Port 8501)                             (Port 5432)
                         |                                       |
                         v                                       v
+---------------------------------------------------------------------------------+
|                       DOCKER BRIDGE NETWORK (sleep_net)                         |
|                                                                                 |
|   +------------------------------------+   Internal     +--------------------+  |
|   |          Streamlit App             |  Connection    |   PostgreSQL 16    |  |
|   |  (sleep-forecasting-app)           | -------------> | (sleep-forecasting-|  |
|   |  - Dual ML Suites (Class. & Reg.)  |   db:5432      |        db)         |  |
|   |  - SHAP Explainability Engine      |                | - Auth Users       |  |
|   |  - Role-Based Patient/Admin Portals|                | - Forecast Records |  |
|   |  - Auto-Fallback to SQLite if DB   |                | - Persistent Vol:  |  |
|   |    unreachable                     |                |   postgres_data    |  |
|   +------------------------------------+                +--------------------+  |
+---------------------------------------------------------------------------------+
```

### ⚙️ Database Connectivity Details
The application automatically checks for PostgreSQL connection at startup using `src/database.py` and `src/config.py`:
1. When running via `docker-compose`, environment variables (`PG_HOST=db`, `PG_PORT=5432`, `PG_DATABASE=sleep_health_db`, `PG_USER=postgres`, `PG_PASSWORD=postgres`) direct the app to connect to the internal `db` service.
2. Tables (`app_users`, `sleep_forecast_records`) and seed accounts (`admin`, `alex`, `elena`, `david`) are initialized automatically on first startup.
3. If PostgreSQL is ever unavailable or stops, the application gracefully falls back to the embedded SQLite database (`data/sleep_records.db`) without crashing.

### 🧪 Run Tests & Training Pipeline Inside Docker
You can execute unit tests or retrain models directly inside the container environment:

```bash
# Run the complete system unit test suite inside Docker
docker-compose exec app python test_system.py

# Run the simulator & reliability tests
docker-compose exec app python -m unittest discover -s tests -p "test_reliability.py"

# Retrain all classification, regression, and clustering models inside Docker
docker-compose exec app python run_pipeline.py
```

### 🪶 Standalone Mode (SQLite Only, No PostgreSQL Container)
If you prefer running a single container without spinning up PostgreSQL:
```bash
docker-compose -f docker-compose.sqlite.yml up --build
```

### 🛠️ Optional: Database Web GUI (Adminer)
To launch a lightweight web-based interface for managing the PostgreSQL database:
```bash
docker-compose --profile tools up -d
```
Open [`http://localhost:8080`](http://localhost:8080) and log in with System: `PostgreSQL`, Server: `db`, Username: `postgres`, Password: `postgres`, Database: `sleep_health_db`.

---

## 📁 Repository Directory Structure

```
personalized-sleep-forecasting/
├── data/
│   ├── Sleep_health_and_lifestyle_dataset.csv  # 374 instances benchmark dataset
│   └── cleaned_sleep_data.csv                  # Processed & engineered features
├── models/                                     # Serialized models & preprocessors
│   ├── classification_models.joblib
│   ├── regression_models.joblib
│   ├── kmeans_model.joblib
│   ├── classification_preprocessor.joblib
│   ├── regression_preprocessor.joblib
│   └── clustering_scaler.joblib
├── reports/                                    # Evaluation metric CSV reports
│   ├── classification_metrics.csv
│   └── regression_metrics.csv
├── src/                                        # Core Source Code
│   ├── __init__.py
│   ├── config.py                               # Configuration & hyperparams
│   ├── data_preprocessing.py                   # Cleaning, features, SMOTE
│   ├── classification_models.py                # RF, XGBoost, LightGBM, MLP
│   ├── regression_models.py                    # RF, XGBoost, Ridge, ElasticNet
│   ├── clustering_models.py                    # K-Means & persona engine
│   ├── explainability.py                       # SHAP explainability engine
│   ├── reliability.py                           # Training-range and category support checks
│   ├── recommender.py                          # Personalized action planner
│   └── pipeline.py                             # Unified end-to-end controller
├── app.py                                      # Streamlit interactive web dashboard
├── web_dashboard.py                            # Standalone lightweight HTTP dashboard
├── run_pipeline.py                             # CLI runner & verification script
├── test_system.py                              # Core system test suite
├── tests/
│   └── test_reliability.py                      # Simulator and support-check tests
├── launch_dashboard.bat                        # One-click Windows native launch script
├── launch_docker.bat                           # One-click Windows Docker Compose launcher
├── Dockerfile                                  # Container image definition
├── docker-compose.yml                          # Multi-container orchestration (App + PostgreSQL)
├── docker-compose.sqlite.yml                   # Standalone single-container mode (SQLite)
├── .dockerignore                               # Context exclusions for efficient builds
├── .env.example                                # Environment variable configuration template
├── requirements.txt                            # Dependencies
├── README.md                                   # Comprehensive documentation
└── project_report.md                           # Detailed academic report
```

---

## 🎯 Advantages & Limitations

### Advantages
* **Personalized, individual-level sleep-quality prediction** rather than one-size-fits-all population averages.
* **Multiple ML models compared** (RF, XGBoost, LightGBM, ANN/MLP, Ridge, ElasticNet) for objective best selection.
* **Combined classification and regression capability** in a single unified system.
* **K-Means-based lifestyle/user profiling** discovering latent behavioral archetypes.
* **SHAP explainability for transparent predictions**, answering *why* a particular risk level was predicted.
* **Built entirely on accessible, reproducible datasets** without requiring invasive wearable hardware.
* **What-if exploration and training-support checks** reuse the existing inference path without changing saved models.

### Limitations
* Relies on cross-sectional tabular data; continuous time-series sensor tracking is not captured.
* Self-reported sleep duration and quality in benchmark datasets contain subjective variance.
* Not intended as a standalone clinical diagnostic device without physician review.
#   S l e e p T r a c k _ A I  
 