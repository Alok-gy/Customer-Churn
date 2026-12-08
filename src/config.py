"""Central configuration, paths, and feature definitions."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

RAW_DATA_PATH = DATA_DIR / "Telco-Customer-Churn.csv"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
SPLITS_PATH = PROCESSED_DIR / "splits.npz"
ANN_MODEL_PATH = MODELS_DIR / "ann_churn_model.keras"
ENSEMBLE_CONFIG_PATH = MODELS_DIR / "ensemble_config.json"
METRICS_CSV_PATH = REPORTS_DIR / "metrics_summary.csv"
ENSEMBLE_NAME = "Combined Ensemble (ML + ANN)"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # Fraction of the full dataset

TARGET_COL = "Churn"
ID_COL = "customerID"

RAW_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED_NUMERIC_COLS = ["AvgMonthlySpend", "ChargeRatio", "NumAddOnServices"]
NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ML_MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "Random Forest": MODELS_DIR / "random_forest.joblib",
    "XGBoost": MODELS_DIR / "xgboost.joblib",
}


def ensure_directories() -> None:
    """Create output directories if they do not already exist."""
    for directory in (DATA_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
