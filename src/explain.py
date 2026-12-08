"""Per-customer explainability using exact XGBoost TreeSHAP contributions."""

from __future__ import annotations

import numpy as np
import xgboost as xgb


def format_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into readable labels."""
    clean = raw_name.replace("num__", "").replace("cat__", "")
    if "_" in clean:
        parts = clean.split("_", 1)
        return f"{parts[0]} = {parts[1]}"
    return clean


def compute_customer_shap(
    xgb_model: object,
    X_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 8,
) -> dict[str, object]:
    """Compute exact TreeSHAP contributions for a single preprocessed customer row."""
    row_2d = np.asarray(X_row, dtype=np.float32).reshape(1, -1)
    dmat = xgb.DMatrix(row_2d)
    contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)[0]

    feature_shap = contribs[:-1]
    base_margin = float(contribs[-1])

    order = np.argsort(np.abs(feature_shap))[::-1][:top_k]
    drivers = []
    for idx in order:
        val = float(feature_shap[idx])
        drivers.append(
            {
                "feature": format_feature_name(feature_names[idx]),
                "raw_feature": feature_names[idx],
                "shap_value": round(val, 4),
                "direction": "Increases Risk" if val >= 0 else "Reduces Risk",
            }
        )

    return {
        "base_margin": round(base_margin, 4),
        "total_margin": round(float(contribs.sum()), 4),
        "drivers": drivers,
    }
