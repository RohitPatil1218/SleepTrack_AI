"""
Configuration module for Personalized Sleep Forecasting System.
Contains file paths, column groupings, model parameters, and target mappings.
"""
import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Load environment variables from .env if present
try:
    from dotenv import load_dotenv
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file)
except ImportError:
    pass

RAW_DATA_PATH = DATA_DIR / "Sleep_health_and_lifestyle_dataset.csv"
CLEANED_DATA_PATH = DATA_DIR / "cleaned_sleep_data.csv"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Feature Groups according to PPT specifications
DEMOGRAPHIC_FEATURES = ["Gender", "Age", "Occupation"]
SLEEP_FEATURES = ["Sleep Duration", "Quality of Sleep"]
LIFESTYLE_FEATURES = ["Physical Activity Level", "Stress Level", "Daily Steps"]
PHYSIOLOGICAL_FEATURES = ["BMI Category", "Systolic_BP", "Diastolic_BP", "Heart Rate"]

# Raw columns
ID_COL = "Person ID"
RAW_BP_COL = "Blood Pressure"
RAW_TARGET_DISORDER = "Sleep Disorder"
TARGET_REGRESSION = "Quality of Sleep"
TARGET_CLASSIFICATION = "Sleep Disorder"

# Database Configuration (Supports 'postgresql' or 'sqlite')
# Defaults to PostgreSQL if PG_HOST / DATABASE_URL is set, or SQLite as reliable fallback
DB_TYPE = os.getenv("DB_TYPE", "postgresql" if os.getenv("DATABASE_URL") or os.getenv("PG_HOST") else "sqlite").lower()
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", "5432"))
PG_DATABASE = os.getenv("PG_DATABASE", "sleep_health_db")
PG_USER = os.getenv("PG_USER", "postgres")
PG_PASSWORD = os.getenv("PG_PASSWORD", "postgres")
DATABASE_URL = os.getenv("DATABASE_URL", None)

# SQLite fallback path
SQLITE_DB_PATH = DATA_DIR / "sleep_records.db"

# Numerical & Categorical features for modelling
NUMERICAL_COLS = [
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "Systolic_BP",
    "Diastolic_BP",
    "Heart Rate",
    "Daily Steps"
]

CATEGORICAL_COLS = [
    "Gender",
    "Occupation",
    "BMI Category"
]

# Classification target classes
DISORDER_CLASSES = ["No Disorder", "Insomnia", "Sleep Apnea"]

# Model Hyperparameters and Defaults
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# K-Means clustering features
CLUSTERING_FEATURES = [
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "Systolic_BP",
    "Diastolic_BP",
    "Heart Rate",
    "Daily Steps"
]
DEFAULT_K_CLUSTERS = 3

# System metadata
PROJECT_METADATA = {
    "title": "Personalized Sleep Forecasting Using Multi-Model Machine Learning",
    "subtitle": "An advanced AI-powered system for individualized sleep-quality prediction, longitudinal tracking, and sleep-disorder classification.",
    "version": "2.0 Enterprise",
    "system": "Clinical & Personal Sleep Intelligence Platform"
}
