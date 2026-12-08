"""What-If retention counterfactual simulator and 12-month Revenue-at-Risk calculator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ensemble import combine_probabilities
from src.inference import predict_positive_proba
from src.preprocess import prepare_inference_frame


def calculate_revenue_at_risk(
    monthly_charges: float,
    churn_prob: float,
    horizon_months: int = 12,
) -> dict[str, float | str]:
    """Compute projected annual revenue, expected revenue at risk, and priority tier."""
    annual_value = float(monthly_charges) * horizon_months
    rev_at_risk = annual_value * float(churn_prob)

    if rev_at_risk >= 750.0:
        priority = "Critical Impact"
    elif rev_at_risk >= 400.0:
        priority = "High Impact"
    elif rev_at_risk >= 150.0:
        priority = "Moderate Impact"
    else:
        priority = "Low Impact"

    return {
        "annual_value": round(annual_value, 2),
        "revenue_at_risk": round(rev_at_risk, 2),
        "priority_tier": priority,
    }


def add_revenue_at_risk_columns(
    df: pd.DataFrame,
    monthly_col: str = "MonthlyCharges",
    prob_col: str = "Churn_Probability",
    horizon_months: int = 12,
) -> pd.DataFrame:
    """Attach Annual_Value_12Mo and Revenue_At_Risk_12Mo columns to a batch dataframe."""
    enriched = df.copy()
    monthly = pd.to_numeric(enriched[monthly_col], errors="coerce").fillna(0.0)
    probs = pd.to_numeric(enriched[prob_col], errors="coerce").fillna(0.0)
    enriched["Annual_Value_12Mo"] = np.round(monthly * horizon_months, 2)
    enriched["Revenue_At_Risk_12Mo"] = np.round(enriched["Annual_Value_12Mo"] * probs, 2)
    return enriched


def _candidate_interventions(profile: dict) -> list[tuple[str, dict]]:
    """Generate realistic retention offer modifications tailored to the customer profile."""
    candidates: list[tuple[str, dict]] = []

    if profile.get("Contract") == "Month-to-month":
        candidates.append(("Upgrade to 1-Year Contract", {"Contract": "One year"}))
        candidates.append(("Upgrade to 2-Year Contract", {"Contract": "Two year"}))

    if profile.get("PaymentMethod") == "Electronic check":
        candidates.append(("Switch to Auto Bank Transfer", {"PaymentMethod": "Bank transfer (automatic)"}))

    if profile.get("InternetService") != "No":
        if profile.get("TechSupport") == "No":
            candidates.append(("Add Tech Support", {"TechSupport": "Yes"}))
        if profile.get("OnlineSecurity") == "No":
            candidates.append(("Add Online Security", {"OnlineSecurity": "Yes"}))

    if float(profile.get("MonthlyCharges", 0.0)) >= 70.0:
        discounted = round(float(profile["MonthlyCharges"]) * 0.85, 2)
        candidates.append(("15% Loyalty Bill Discount", {"MonthlyCharges": discounted}))

    if profile.get("Contract") == "Month-to-month" and profile.get("PaymentMethod") == "Electronic check":
        candidates.append(
            (
                "Bundle: 1-Year Contract + Auto-Pay",
                {"Contract": "One year", "PaymentMethod": "Bank transfer (automatic)"},
            )
        )

    return candidates


def simulate_what_if_offers(
    profile: dict,
    base_prob: float,
    preprocessor,
    models: dict[str, object],
    weights: dict[str, float] | None = None,
    horizon_months: int = 12,
) -> list[dict]:
    """Evaluate applicable retention offers in one batch and sort by largest risk drop."""
    candidates = _candidate_interventions(profile)
    if not candidates:
        return []

    scenario_rows = []
    labels = []
    new_monthly_list = []
    for label, patch in candidates:
        modified = {**profile, **patch}
        scenario_rows.append(modified)
        labels.append(label)
        new_monthly_list.append(float(modified["MonthlyCharges"]))

    batch_df = pd.DataFrame(scenario_rows)
    engineered = prepare_inference_frame(batch_df)
    X_batch = preprocessor.transform(engineered).astype("float32")

    probs_map = {name: predict_positive_proba(mdl, X_batch) for name, mdl in models.items()}
    combined_probs = combine_probabilities(probs_map, weights)

    base_monthly = float(profile.get("MonthlyCharges", 0.0))
    base_risk_dollars = base_monthly * horizon_months * float(base_prob)

    results = []
    for idx, label in enumerate(labels):
        new_prob = float(combined_probs[idx])
        delta_prob = new_prob - float(base_prob)
        new_risk_dollars = new_monthly_list[idx] * horizon_months * new_prob
        protected_revenue = base_risk_dollars - new_risk_dollars

        results.append(
            {
                "offer": label,
                "new_probability": round(new_prob, 4),
                "delta_probability": round(delta_prob, 4),
                "protected_revenue_12mo": round(protected_revenue, 2),
            }
        )

    results.sort(key=lambda item: item["delta_probability"])
    return results
