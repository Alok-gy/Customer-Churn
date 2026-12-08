"""Pytest suite covering preprocessing, ensemble scoring, explainability, and FastAPI endpoints."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from api import (
    CustomerProfile,
    app as fastapi_app,
    get_metrics,
    health_check,
    predict_batch,
    predict_single,
)
from src.config import (
    ANN_MODEL_PATH,
    ENSEMBLE_CONFIG_PATH,
    ML_MODEL_FILES,
    PREPROCESSOR_PATH,
)
from src.ensemble import combine_probabilities, compute_ensemble_weights, load_ensemble_config
from src.evaluate import load_all_models, predict_positive_proba
from src.explain import compute_customer_shap
from src.preprocess import clean_dataframe, engineer_features, prepare_inference_frame
from src.retention import (
    add_revenue_at_risk_columns,
    calculate_revenue_at_risk,
    simulate_what_if_offers,
)


def _sample_customer_dict(**overrides) -> dict:
    base = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.5,
        "TotalCharges": 191.0,
    }
    base.update(overrides)
    return base


def test_clean_and_engineer_handles_zero_tenure_blank_total_charges():
    df = pd.DataFrame(
        [
            {
                "customerID": "0001-TEST",
                **_sample_customer_dict(tenure=0, MonthlyCharges=50.0, TotalCharges="   "),
                "Churn": "No",
            }
        ]
    )
    cleaned = clean_dataframe(df)
    assert "customerID" not in cleaned.columns
    assert cleaned["TotalCharges"].iloc[0] == 0.0
    assert cleaned["SeniorCitizen"].iloc[0] == "0"

    engineered = engineer_features(cleaned)
    assert engineered["AvgMonthlySpend"].iloc[0] == 0.0
    assert engineered["NumAddOnServices"].iloc[0] == 2  # StreamingTV + StreamingMovies


def test_saved_artifacts_exist_and_transform_cleanly():
    assert PREPROCESSOR_PATH.exists()
    assert ANN_MODEL_PATH.exists()
    assert ENSEMBLE_CONFIG_PATH.exists()
    for path in ML_MODEL_FILES.values():
        assert path.exists()

    pre = joblib.load(PREPROCESSOR_PATH)
    df = pd.DataFrame([_sample_customer_dict()])
    X = pre.transform(prepare_inference_frame(df)).astype("float32")
    assert X.shape == (1, 33)
    assert not np.isnan(X).any()


def test_ensemble_weights_and_probability_combination():
    y_val = np.array([0, 0, 1, 1, 0, 1])
    val_probs = {
        "ModelA": np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7]),
        "ModelB": np.array([0.2, 0.4, 0.7, 0.6, 0.3, 0.8]),
    }
    weights = compute_ensemble_weights(val_probs, y_val)
    assert abs(sum(weights.values()) - 1.0) < 1e-2

    combined = combine_probabilities(val_probs, weights)
    assert combined.shape == (6,)
    assert np.all((combined >= 0.0) & (combined <= 1.0))


def test_treeshap_customer_explanation():
    pre = joblib.load(PREPROCESSOR_PATH)
    xgb_model = joblib.load(ML_MODEL_FILES["XGBoost"])
    df = pd.DataFrame([_sample_customer_dict()])
    X = pre.transform(prepare_inference_frame(df)).astype("float32")
    feature_names = list(pre.get_feature_names_out())

    result = compute_customer_shap(xgb_model, X[0], feature_names, top_k=5)
    assert len(result["drivers"]) == 5
    assert all("feature" in d and "shap_value" in d for d in result["drivers"])


def test_fastapi_endpoints_and_schema():
    route_paths = {route.path for route in fastapi_app.routes}
    assert {"/health", "/metrics", "/predict", "/predict/batch"}.issubset(route_paths)

    body = health_check()
    assert body["status"] == "ok"
    assert "TensorFlow ANN" in body["models_loaded"]

    metrics = get_metrics()
    assert len(metrics["metrics"]) >= 4

    high_risk = CustomerProfile(**_sample_customer_dict())
    low_risk = CustomerProfile(
        **_sample_customer_dict(
            tenure=60,
            Contract="Two year",
            InternetService="DSL",
            OnlineSecurity="Yes",
            TechSupport="Yes",
            PaymentMethod="Bank transfer (automatic)",
            MonthlyCharges=65.0,
            TotalCharges=3900.0,
        )
    )

    p_high = predict_single(high_risk)
    p_low = predict_single(low_risk)
    assert p_high["combined_probability"] > p_low["combined_probability"]
    assert p_high["predicted_churn"] is True
    assert p_low["predicted_churn"] is False
    assert len(p_high["top_drivers"]) == 5

    batch_resp = predict_batch([high_risk, low_risk])
    assert batch_resp["count"] == 2
    assert len(batch_resp["predictions"]) == 2

    with pytest.raises(ValidationError):
        CustomerProfile(tenure=-5)


def test_revenue_at_risk_and_what_if_simulator():
    rev = calculate_revenue_at_risk(monthly_charges=100.0, churn_prob=0.80, horizon_months=12)
    assert rev["annual_value"] == 1200.0
    assert rev["revenue_at_risk"] == 960.0
    assert rev["priority_tier"] == "Critical Impact"

    batch_df = pd.DataFrame(
        [
            {"MonthlyCharges": 100.0, "Churn_Probability": 0.8},
            {"MonthlyCharges": 30.0, "Churn_Probability": 0.2},
        ]
    )
    enriched = add_revenue_at_risk_columns(batch_df)
    assert enriched["Annual_Value_12Mo"].tolist() == [1200.0, 360.0]
    assert enriched["Revenue_At_Risk_12Mo"].tolist() == [960.0, 72.0]

    pre = joblib.load(PREPROCESSOR_PATH)
    models = load_all_models()
    weights = load_ensemble_config().get("weights", {})
    profile = _sample_customer_dict()
    X_row = pre.transform(prepare_inference_frame(pd.DataFrame([profile]))).astype("float32")
    probs_vec = {name: predict_positive_proba(mdl, X_row) for name, mdl in models.items()}
    base_prob = float(combine_probabilities(probs_vec, weights)[0])

    offers = simulate_what_if_offers(profile, base_prob, pre, models, weights)
    assert len(offers) >= 4
    assert offers[0]["delta_probability"] < 0
    assert offers[0]["protected_revenue_12mo"] > 0
    assert offers == sorted(offers, key=lambda item: item["delta_probability"])
