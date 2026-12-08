"""Unified evaluation, threshold tuning, and visualization for ML and TensorFlow ANN models."""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    ENSEMBLE_NAME,
    METRICS_CSV_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    ensure_directories,
)
from src.ensemble import combine_probabilities, compute_ensemble_weights, save_ensemble_config
from src.inference import load_all_models, predict_positive_proba
from src.preprocess import load_splits


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Find the probability threshold on validation data that maximizes F1-score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.clip(precisions[:-1] + recalls[:-1], 1e-9, None)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def plot_roc_and_pr_curves(
    y_test: np.ndarray,
    prob_map: dict[str, np.ndarray],
) -> None:
    """Save side-by-side ROC and Precision-Recall comparison curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, probs in prob_map.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, linewidth=2, label=f"{name} (AP = {pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    axes[0].set_title("ROC Curve Comparison (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    baseline_prevalence = float(y_test.mean())
    axes[1].axhline(baseline_prevalence, color="k", linestyle="--", alpha=0.5, label=f"No-Skill ({baseline_prevalence:.2f})")
    axes[1].set_title("Precision-Recall Curve Comparison (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "roc_comparison.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(
    y_test: np.ndarray,
    prob_map: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> None:
    """Save a grid of confusion matrices evaluated at each model's tuned threshold."""
    n_models = len(prob_map)
    cols = 2
    rows = (n_models + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(11, 4.5 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (name, probs) in enumerate(prob_map.items()):
        thresh = thresholds[name]
        preds = (probs >= thresh).astype(int)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Stay (0)", "Churn (1)"],
            yticklabels=["Stay (0)", "Churn (1)"],
            ax=axes_flat[idx],
        )
        axes_flat[idx].set_title(f"{name} (Threshold = {thresh:.2f})")
        axes_flat[idx].set_xlabel("Predicted")
        axes_flat[idx].set_ylabel("Actual")

    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(models: dict[str, object], feature_names: list[str]) -> None:
    """Plot top 12 feature importances from XGBoost (or Random Forest fallback)."""
    model = models.get("XGBoost") or models.get("Random Forest")
    if model is None or not hasattr(model, "feature_importances_"):
        return

    model_label = "XGBoost" if "XGBoost" in models else "Random Forest"
    clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feature_names]
    importances = pd.Series(model.feature_importances_, index=clean_names).sort_values(ascending=True).tail(12)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    importances.plot(kind="barh", color="#2b7bba", ax=ax)
    ax.set_title(f"Top 12 Churn Drivers ({model_label} Feature Importance)")
    ax.set_xlabel("Relative Importance")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def _build_metric_row(
    name: str,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    best_thresh: float,
) -> dict[str, float | str]:
    """Compute held-out test metrics for a single model or combined ensemble."""
    preds_default = (test_probs >= 0.5).astype(int)
    preds_tuned = (test_probs >= best_thresh).astype(int)
    return {
        "Model": name,
        "ROC_AUC": round(float(roc_auc_score(y_test, test_probs)), 4),
        "PR_AUC": round(float(average_precision_score(y_test, test_probs)), 4),
        "Accuracy@0.50": round(float(accuracy_score(y_test, preds_default)), 4),
        "Precision@0.50": round(float(precision_score(y_test, preds_default, zero_division=0)), 4),
        "Recall@0.50": round(float(recall_score(y_test, preds_default, zero_division=0)), 4),
        "F1@0.50": round(float(f1_score(y_test, preds_default, zero_division=0)), 4),
        "Tuned_Threshold": round(best_thresh, 4),
        "Precision@Tuned": round(float(precision_score(y_test, preds_tuned, zero_division=0)), 4),
        "Recall@Tuned": round(float(recall_score(y_test, preds_tuned, zero_division=0)), 4),
        "F1@Tuned": round(float(f1_score(y_test, preds_tuned, zero_division=0)), 4),
    }


def evaluate_all_models() -> pd.DataFrame:
    """Evaluate all trained models and their weighted ensemble on the held-out test set."""
    ensure_directories()
    _, X_val, X_test, _, y_val, y_test, feature_names = load_splits()
    models = load_all_models()
    if not models:
        raise RuntimeError("No trained models found. Run train_ml.py and train_ann.py first.")

    records: list[dict[str, float | str]] = []
    val_probs_map: dict[str, np.ndarray] = {}
    test_probs_map: dict[str, np.ndarray] = {}
    optimal_thresholds: dict[str, float] = {}

    for name, model in models.items():
        val_probs = predict_positive_proba(model, X_val)
        best_thresh = find_best_f1_threshold(y_val, val_probs)
        val_probs_map[name] = val_probs
        optimal_thresholds[name] = round(best_thresh, 4)

        test_probs = predict_positive_proba(model, X_test)
        test_probs_map[name] = test_probs
        records.append(_build_metric_row(name, y_test, test_probs, best_thresh))

    # Build and evaluate the combined ML + TensorFlow ANN ensemble
    weights = compute_ensemble_weights(val_probs_map, y_val)
    val_ensemble_probs = combine_probabilities(val_probs_map, weights)
    ensemble_thresh = find_best_f1_threshold(y_val, val_ensemble_probs)
    test_ensemble_probs = combine_probabilities(test_probs_map, weights)

    optimal_thresholds[ENSEMBLE_NAME] = round(ensemble_thresh, 4)
    test_probs_map[ENSEMBLE_NAME] = test_ensemble_probs
    records.append(_build_metric_row(ENSEMBLE_NAME, y_test, test_ensemble_probs, ensemble_thresh))
    save_ensemble_config(weights=weights, threshold=ensemble_thresh)

    results_df = pd.DataFrame(records).sort_values(by="ROC_AUC", ascending=False).reset_index(drop=True)
    results_df.to_csv(METRICS_CSV_PATH, index=False)

    with open(MODELS_DIR / "optimal_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(optimal_thresholds, f, indent=2)

    plot_roc_and_pr_curves(y_test, test_probs_map)
    plot_confusion_matrices(y_test, test_probs_map, optimal_thresholds)
    plot_feature_importance(models, feature_names)

    print("\n=== Ensemble Weights (Validation ROC-AUC) ===")
    for name, w in weights.items():
        print(f"  {name}: {w:.4f}")
    print("\n=== Test Set Model Comparison ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved metrics to {METRICS_CSV_PATH} and plots to {REPORTS_DIR}")
    return results_df


if __name__ == "__main__":
    evaluate_all_models()
