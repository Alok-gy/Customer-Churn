"""Weighted probability ensemble combining classical ML models and TensorFlow ANN."""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import ENSEMBLE_CONFIG_PATH


def compute_ensemble_weights(
    val_probs_map: dict[str, np.ndarray],
    y_val: np.ndarray,
) -> dict[str, float]:
    """Compute normalized soft-voting weights from validation ROC-AUC above chance."""
    raw_scores: dict[str, float] = {}
    for name, probs in val_probs_map.items():
        auc = float(roc_auc_score(y_val, probs))
        raw_scores[name] = max(auc - 0.5, 1e-3)

    total = sum(raw_scores.values())
    return {name: round(score / total, 4) for name, score in raw_scores.items()}


def combine_probabilities(
    probs_map: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Blend per-model 1D probability arrays into a single combined churn probability."""
    if not probs_map:
        raise ValueError("probs_map cannot be empty.")

    names = list(probs_map.keys())
    if weights:
        raw_w = np.array([float(weights.get(n, 0.0)) for n in names], dtype=np.float64)
        if raw_w.sum() <= 0:
            raw_w = np.ones(len(names), dtype=np.float64)
    else:
        raw_w = np.ones(len(names), dtype=np.float64)

    norm_w = raw_w / raw_w.sum()
    stacked = np.vstack([np.asarray(probs_map[n], dtype=np.float64) for n in names])
    return np.average(stacked, axis=0, weights=norm_w)


def save_ensemble_config(weights: dict[str, float], threshold: float) -> None:
    """Persist ensemble weights and tuned threshold to disk."""
    ENSEMBLE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "weights": weights,
        "threshold": round(float(threshold), 4),
    }
    with open(ENSEMBLE_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_ensemble_config() -> dict:
    """Load saved ensemble weights and threshold if available."""
    if not ENSEMBLE_CONFIG_PATH.exists():
        return {"weights": {}, "threshold": 0.5}
    with open(ENSEMBLE_CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)
