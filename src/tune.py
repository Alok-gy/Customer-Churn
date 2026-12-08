"""Hyperparameter & class-imbalance tuning for ML models and TensorFlow ANN."""

from __future__ import annotations

import json

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from xgboost import XGBClassifier

from src.config import (
    ANN_MODEL_PATH,
    ML_MODEL_FILES,
    MODELS_DIR,
    RANDOM_STATE,
    ensure_directories,
)
from src.evaluate import evaluate_all_models, predict_positive_proba
from src.preprocess import compute_balanced_weights, load_splits


def find_best_fbeta_threshold(y_true: np.ndarray, probs: np.ndarray, beta: float = 2.0) -> float:
    """Find probability threshold on validation data maximizing F-beta (e.g., F2 for high recall)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, probs)
    if len(thresholds) == 0:
        return 0.5
    beta_sq = beta ** 2
    denom = (beta_sq * precisions[:-1]) + recalls[:-1]
    scores = ((1 + beta_sq) * precisions[:-1] * recalls[:-1]) / np.clip(denom, 1e-9, None)
    return float(thresholds[int(np.argmax(scores))])


def tune_classical_models(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> dict[str, dict]:
    """Tune Logistic Regression, Random Forest, and XGBoost with StratifiedKFold CV."""
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    base_pos_weight = float((y_train == 0).sum() / max(int((y_train == 1).sum()), 1))

    summary: dict[str, dict] = {}

    # 1. Logistic Regression
    lr_search = RandomizedSearchCV(
        LogisticRegression(max_iter=1500, random_state=RANDOM_STATE),
        param_distributions={
            "C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
            "class_weight": ["balanced", {0: 1.0, 1: 2.0}, {0: 1.0, 1: 2.5}],
        },
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    lr_search.fit(X_train, y_train)
    lr_best = lr_search.best_estimator_
    lr_val_auc = float(roc_auc_score(y_val, lr_best.predict_proba(X_val)[:, 1]))
    joblib.dump(lr_best, ML_MODEL_FILES["Logistic Regression"])
    summary["Logistic Regression"] = {"best_params": lr_search.best_params_, "val_roc_auc": round(lr_val_auc, 4)}
    print(f"[Tuned LogReg] Val ROC-AUC: {lr_val_auc:.4f} | Params: {lr_search.best_params_}")

    # 2. Random Forest
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        param_distributions={
            "n_estimators": [250, 350, 500],
            "max_depth": [6, 8, 10, 12],
            "min_samples_leaf": [2, 4, 6, 8],
            "max_features": ["sqrt", "log2", 0.4],
            "class_weight": ["balanced", "balanced_subsample"],
        },
        n_iter=16,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf_search.fit(X_train, y_train)
    rf_best = rf_search.best_estimator_
    rf_val_auc = float(roc_auc_score(y_val, rf_best.predict_proba(X_val)[:, 1]))
    joblib.dump(rf_best, ML_MODEL_FILES["Random Forest"])
    summary["Random Forest"] = {"best_params": rf_search.best_params_, "val_roc_auc": round(rf_val_auc, 4)}
    print(f"[Tuned Random Forest] Val ROC-AUC: {rf_val_auc:.4f} | Params: {rf_search.best_params_}")

    # 3. XGBoost
    xgb_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="auc", random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions={
            "n_estimators": [200, 300, 450],
            "learning_rate": [0.02, 0.03, 0.05],
            "max_depth": [3, 4, 5],
            "subsample": [0.75, 0.85, 0.95],
            "colsample_bytree": [0.75, 0.85, 0.95],
            "min_child_weight": [1, 3, 5],
            "reg_lambda": [1.0, 2.0, 5.0],
            "scale_pos_weight": [base_pos_weight * 0.8, base_pos_weight, base_pos_weight * 1.2],
        },
        n_iter=18,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    xgb_search.fit(X_train, y_train)
    xgb_best = xgb_search.best_estimator_
    xgb_val_auc = float(roc_auc_score(y_val, xgb_best.predict_proba(X_val)[:, 1]))
    joblib.dump(xgb_best, ML_MODEL_FILES["XGBoost"])
    summary["XGBoost"] = {"best_params": {k: round(v, 4) if isinstance(v, float) else v for k, v in xgb_search.best_params_.items()}, "val_roc_auc": round(xgb_val_auc, 4)}
    print(f"[Tuned XGBoost] Val ROC-AUC: {xgb_val_auc:.4f} | Params: {summary['XGBoost']['best_params']}")

    return summary


def _build_custom_ann(input_dim: int, units: tuple[int, ...], dropout: float, lr: float, l2_val: float) -> keras.Model:
    l2_reg = regularizers.l2(l2_val)
    layer_list: list[layers.Layer] = [layers.Input(shape=(input_dim,))]
    for u in units:
        layer_list.extend(
            [
                layers.Dense(u, activation="relu", kernel_regularizer=l2_reg),
                layers.BatchNormalization(),
                layers.Dropout(dropout),
            ]
        )
    layer_list.append(layers.Dense(1, activation="sigmoid"))
    model = keras.Sequential(layer_list, name="TunedTelcoChurnANN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="roc_auc")],
    )
    return model


def tune_ann_model(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> dict:
    """Run a validation-guided sweep over TensorFlow ANN architectures and learning rates."""
    class_weights = compute_balanced_weights(y_train)
    candidates = [
        {"units": (64, 32, 16), "dropout": 0.30, "lr": 1e-3, "l2": 1e-4},
        {"units": (96, 48, 24), "dropout": 0.35, "lr": 7e-4, "l2": 2e-4},
        {"units": (48, 24), "dropout": 0.25, "lr": 1e-3, "l2": 1e-4},
        {"units": (64, 32), "dropout": 0.20, "lr": 5e-4, "l2": 5e-4},
    ]

    best_auc = -1.0
    best_cfg: dict = {}
    best_model: keras.Model | None = None

    for idx, cfg in enumerate(candidates, start=1):
        keras.utils.set_random_seed(RANDOM_STATE + idx)
        model = _build_custom_ann(
            input_dim=X_train.shape[1],
            units=cfg["units"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            l2_val=cfg["l2"],
        )
        cb = [
            keras.callbacks.EarlyStopping(
                monitor="val_roc_auc",
                mode="max",
                patience=12,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=5,
                min_lr=1e-5,
            ),
        ]
        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=65,
            batch_size=64,
            class_weight=class_weights,
            callbacks=cb,
            verbose=0,
        )
        val_probs = model.predict(X_val, verbose=0).ravel()
        val_auc = float(roc_auc_score(y_val, val_probs))
        print(f"[ANN Candidate {idx}] {cfg} -> Val ROC-AUC: {val_auc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            best_cfg = cfg
            best_model = model

    if best_model is not None:
        # Preserve existing model if already strictly better on val set
        if ANN_MODEL_PATH.exists():
            existing = keras.models.load_model(ANN_MODEL_PATH)
            existing_auc = float(roc_auc_score(y_val, predict_positive_proba(existing, X_val)))
            if existing_auc > best_auc:
                print(f"Keeping existing ANN (Val ROC-AUC {existing_auc:.4f} >= {best_auc:.4f})")
                return {"best_config": "baseline", "val_roc_auc": round(existing_auc, 4)}
        best_model.save(ANN_MODEL_PATH)

    return {"best_config": {**best_cfg, "units": list(best_cfg["units"])}, "val_roc_auc": round(best_auc, 4)}


def run_tuning() -> dict:
    """Tune all models, save tuning metadata + high-recall F2 thresholds, and re-evaluate."""
    ensure_directories()
    X_train, X_val, _, y_train, y_val, _, _ = load_splits()

    ml_summary = tune_classical_models(X_train, y_train, X_val, y_val)
    ann_summary = tune_ann_model(X_train, y_train, X_val, y_val)

    # Re-evaluate all models + ensemble with tuned weights and test metrics
    evaluate_all_models()

    # Compute high-recall F2 thresholds alongside F1 thresholds
    from src.ensemble import combine_probabilities, load_ensemble_config
    from src.evaluate import load_all_models

    models = load_all_models()
    ensemble_cfg = load_ensemble_config()
    val_probs_map = {name: predict_positive_proba(m, X_val) for name, m in models.items()}
    val_probs_map["Combined Ensemble (ML + ANN)"] = combine_probabilities(
        val_probs_map, ensemble_cfg.get("weights", {})
    )
    f2_thresholds = {
        name: round(find_best_fbeta_threshold(y_val, probs, beta=2.0), 4)
        for name, probs in val_probs_map.items()
    }

    tuning_summary = {
        "classical_ml": ml_summary,
        "tensorflow_ann": ann_summary,
        "high_recall_f2_thresholds": f2_thresholds,
    }
    with open(MODELS_DIR / "tuning_summary.json", "w", encoding="utf-8") as f:
        json.dump(tuning_summary, f, indent=2)

    print("\nSaved tuning summary and high-recall F2 thresholds to models/tuning_summary.json")
    return tuning_summary


if __name__ == "__main__":
    run_tuning()
