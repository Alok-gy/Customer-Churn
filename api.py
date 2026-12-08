"""FastAPI REST service for Telco Customer Churn Prediction (ML + TensorFlow ANN)."""

from __future__ import annotations

from functools import lru_cache
import json
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ENSEMBLE_NAME, METRICS_CSV_PATH, MODELS_DIR, PREPROCESSOR_PATH
from src.ensemble import combine_probabilities, load_ensemble_config
from src.explain import compute_customer_shap
from src.inference import load_all_models, predict_positive_proba
from src.preprocess import prepare_inference_frame

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Predict customer churn using classical ML models, a TensorFlow ANN, and a weighted Combined Ensemble.",
    version="1.0.0",
)


class CustomerProfile(BaseModel):
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(default=12, ge=0, le=120)
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["No", "Yes", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["No", "Yes", "No internet service"] = "No"
    OnlineBackup: Literal["No", "Yes", "No internet service"] = "No"
    DeviceProtection: Literal["No", "Yes", "No internet service"] = "No"
    TechSupport: Literal["No", "Yes", "No internet service"] = "No"
    StreamingTV: Literal["No", "Yes", "No internet service"] = "Yes"
    StreamingMovies: Literal["No", "Yes", "No internet service"] = "Yes"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(default=85.0, ge=0.0)
    TotalCharges: float = Field(default=1020.0, ge=0.0)


@lru_cache(maxsize=1)
def _get_bundle() -> tuple:
    if not PREPROCESSOR_PATH.exists():
        raise RuntimeError("Trained artifacts not found. Run `python train_all.py` first.")
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    models = load_all_models()
    ensemble_cfg = load_ensemble_config()

    thresholds_path = MODELS_DIR / "optimal_thresholds.json"
    thresholds: dict[str, float] = {}
    if thresholds_path.exists():
        with open(thresholds_path, encoding="utf-8") as f:
            thresholds = json.load(f)

    return preprocessor, models, ensemble_cfg, thresholds


def _risk_tier(prob: float, threshold: float) -> str:
    if prob >= max(threshold, 0.65):
        return "High Risk"
    if prob >= threshold:
        return "Elevated Risk"
    return "Low Risk"


@app.get("/health")
def health_check() -> dict:
    """Return service status, loaded models, and ensemble weights."""
    try:
        _, models, ensemble_cfg, _ = _get_bundle()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "status": "ok",
        "models_loaded": list(models.keys()),
        "ensemble_name": ENSEMBLE_NAME,
        "ensemble_weights": ensemble_cfg.get("weights", {}),
    }


@app.get("/metrics")
def get_metrics() -> dict:
    """Return held-out test set evaluation metrics."""
    if not METRICS_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Metrics summary not found.")
    df = pd.read_csv(METRICS_CSV_PATH)
    return {"metrics": df.to_dict(orient="records")}


@app.post("/predict")
def predict_single(profile: CustomerProfile) -> dict:
    """Score a single customer profile using all ML models, TensorFlow ANN, and Combined Ensemble."""
    preprocessor, models, ensemble_cfg, thresholds = _get_bundle()

    raw_df = pd.DataFrame([profile.model_dump()])
    engineered = prepare_inference_frame(raw_df)
    X_proc = preprocessor.transform(engineered).astype("float32")

    probs_vec = {name: predict_positive_proba(mdl, X_proc) for name, mdl in models.items()}
    weights = ensemble_cfg.get("weights", {})
    combined_prob = float(combine_probabilities(probs_vec, weights)[0])
    threshold = float(thresholds.get(ENSEMBLE_NAME, ensemble_cfg.get("threshold", 0.5)))

    top_drivers = []
    if "XGBoost" in models:
        feature_names = list(preprocessor.get_feature_names_out())
        top_drivers = compute_customer_shap(models["XGBoost"], X_proc[0], feature_names, top_k=5)["drivers"]

    return {
        "combined_probability": round(combined_prob, 4),
        "threshold": round(threshold, 4),
        "predicted_churn": bool(combined_prob >= threshold),
        "risk_tier": _risk_tier(combined_prob, threshold),
        "model_probabilities": {name: round(float(vec[0]), 4) for name, vec in probs_vec.items()},
        "top_drivers": top_drivers,
    }


@app.post("/predict/batch")
def predict_batch(profiles: list[CustomerProfile]) -> dict:
    """Score a batch of customer profiles with the Combined Ensemble."""
    if not profiles:
        raise HTTPException(status_code=400, detail="Batch must contain at least one customer profile.")

    preprocessor, models, ensemble_cfg, thresholds = _get_bundle()
    raw_df = pd.DataFrame([p.model_dump() for p in profiles])
    engineered = prepare_inference_frame(raw_df)
    X_proc = preprocessor.transform(engineered).astype("float32")

    probs_vec = {name: predict_positive_proba(mdl, X_proc) for name, mdl in models.items()}
    weights = ensemble_cfg.get("weights", {})
    combined_probs = combine_probabilities(probs_vec, weights)
    threshold = float(thresholds.get(ENSEMBLE_NAME, ensemble_cfg.get("threshold", 0.5)))

    results = []
    for idx, prob in enumerate(combined_probs):
        p_val = float(prob)
        results.append(
            {
                "index": idx,
                "combined_probability": round(p_val, 4),
                "predicted_churn": bool(p_val >= threshold),
                "risk_tier": _risk_tier(p_val, threshold),
            }
        )

    return {"count": len(results), "threshold": round(threshold, 4), "predictions": results}
