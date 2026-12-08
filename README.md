# Telco Customer Churn Prediction (ML + TensorFlow ANN)

End-to-end customer churn prediction pipeline comparing classical Machine Learning models (**Logistic Regression**, **Random Forest**, **XGBoost**), a **TensorFlow/Keras Artificial Neural Network (ANN)**, and a validation-weighted **Combined Ensemble (ML + ANN)** on the IBM Telco Customer Churn dataset.

## Project Structure
- `data/Telco-Customer-Churn.csv` — Raw dataset (7,043 customers, 21 columns)
- `src/config.py` — Paths, feature groups, and model registry
- `src/preprocess.py` — Cleaning, domain feature engineering (`AvgMonthlySpend`, `ChargeRatio`, `NumAddOnServices`), stratified 70/15/15 split, and `ColumnTransformer` preprocessing
- `src/train_ml.py` — Classical ML training with class-imbalance handling
- `src/train_ann.py` — TensorFlow/Keras MLP (`Dense`, `BatchNormalization`, `Dropout`, L2 regularization, `EarlyStopping`, `ReduceLROnPlateau`)
- `src/tune.py` — Cross-validated hyperparameter tuning + ANN sweep + high-recall F2 thresholds
- `src/ensemble.py` — Validation ROC-AUC weighted probability blending
- `src/explain.py` — Per-customer exact XGBoost TreeSHAP feature contributions
- `src/evaluate.py` — Held-out test evaluation, threshold tuning, ROC/PR curves, confusion matrices, and feature importance
- `train_all.py` — Single entry point to run the full baseline training & evaluation pipeline
- `app.py` — Customer Retention Analytics Hub (Streamlit UI with live telemetry, TreeSHAP explainability, benchmarks, and batch CSV scoring)
- `api.py` — FastAPI REST service (`/health`, `/metrics`, `/predict`, `/predict/batch`)
- `tests/test_pipeline.py` — Pytest suite covering preprocessing, ensemble math, TreeSHAP, and FastAPI endpoints
- `notebooks/eda_and_modeling.ipynb` — Exploratory Data Analysis & modeling walkthrough notebook

## Usage

1. Run baseline training and evaluation:
   ```bash
   python train_all.py
   ```

2. Run hyperparameter tuning & imbalance optimization:
   ```bash
   python -m src.tune
   ```

3. Launch the Streamlit UI:
   ```bash
   streamlit run app.py
   ```

4. Launch the FastAPI REST API:
   ```bash
   uvicorn api:app --reload --port 8000
   ```

5. Run the test suite:
   ```bash
   pytest -v
   ```
