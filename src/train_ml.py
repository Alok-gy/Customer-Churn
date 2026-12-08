"""Train classical ML models (Logistic Regression, Random Forest, XGBoost)."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

from src.config import ML_MODEL_FILES, RANDOM_STATE, ensure_directories
from src.preprocess import load_splits


def train_classical_models() -> dict[str, object]:
    """Train Logistic Regression, Random Forest, and XGBoost on the preprocessed splits."""
    ensure_directories()
    X_train, X_val, _, y_train, y_val, _, _ = load_splits()

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    models: dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            scale_pos_weight=scale_pos_weight,
            eval_metric="auc",
            early_stopping_rounds=30,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    trained: dict[str, object] = {}
    for name, model in models.items():
        if name == "XGBoost":
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_train, y_train)

        val_probs = model.predict_proba(X_val)[:, 1]
        val_preds = (val_probs >= 0.5).astype(int)
        val_auc = roc_auc_score(y_val, val_probs)
        val_f1 = f1_score(y_val, val_preds)

        joblib.dump(model, ML_MODEL_FILES[name])
        trained[name] = model
        print(f"[{name}] Val ROC-AUC: {val_auc:.4f} | Val F1 (@0.50): {val_f1:.4f}")

    return trained


if __name__ == "__main__":
    train_classical_models()
