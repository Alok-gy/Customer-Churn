"""Data cleaning, feature engineering, preprocessing, and stratified splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    ADDON_SERVICE_COLS,
    CATEGORICAL_COLS,
    ID_COL,
    NUMERIC_COLS,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SPLITS_PATH,
    TARGET_COL,
    TEST_SIZE,
    VAL_SIZE,
    ensure_directories,
)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column types and remove identifier columns."""
    cleaned = df.copy()
    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    # Blank strings in TotalCharges occur when tenure == 0; coerce to NaN then fill 0 where tenure == 0.
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    zero_tenure_mask = (cleaned["tenure"] == 0) & cleaned["TotalCharges"].isna()
    cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Treat SeniorCitizen uniformly as string category ("0"/"1") for OneHotEncoder.
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(str)
    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-specific numeric features without altering target."""
    featured = df.copy()
    safe_tenure = featured["tenure"].clip(lower=1)
    total_charges = featured["TotalCharges"].fillna(featured["MonthlyCharges"] * featured["tenure"])

    featured["AvgMonthlySpend"] = total_charges / safe_tenure
    featured["ChargeRatio"] = featured["MonthlyCharges"] / featured["AvgMonthlySpend"].clip(lower=1e-3)
    featured["NumAddOnServices"] = (featured[ADDON_SERVICE_COLS] == "Yes").sum(axis=1)
    return featured


def build_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for numeric scaling and one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def prepare_inference_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Apply identical cleaning and feature engineering to inference inputs."""
    cleaned = clean_dataframe(raw_df)
    if TARGET_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[TARGET_COL])
    return engineer_features(cleaned)


def compute_balanced_weights(y_train: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights from training labels."""
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def run_preprocessing(
    csv_path: Path = RAW_DATA_PATH,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load raw data, split 70/15/15 stratified, fit preprocessor on train only, and save artifacts."""
    ensure_directories()

    raw_df = pd.read_csv(csv_path)
    cleaned = clean_dataframe(raw_df)
    y = (cleaned[TARGET_COL].str.strip() == "Yes").astype(np.int32).to_numpy()
    X_raw = engineer_features(cleaned.drop(columns=[TARGET_COL]))

    # Stratified split: 15% test, 15% val, 70% train
    X_temp, X_test_df, y_temp, y_test = train_test_split(
        X_raw, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    val_relative_size = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_relative_size, stratify=y_temp, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_val = preprocessor.transform(X_val_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_df).astype(np.float32)

    feature_names = list(preprocessor.get_feature_names_out())

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    np.savez(
        SPLITS_PATH,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=np.array(feature_names, dtype=object),
    )

    print(f"Preprocessing complete -> Features: {X_train.shape[1]}")
    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
    print(f"Churn rate -> Train: {y_train.mean():.3f} | Val: {y_val.mean():.3f} | Test: {y_test.mean():.3f}")
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


def load_splits() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load preprocessed train/val/test splits from disk, generating them if missing."""
    if not SPLITS_PATH.exists() or not PREPROCESSOR_PATH.exists():
        return run_preprocessing()

    data = np.load(SPLITS_PATH, allow_pickle=True)
    return (
        data["X_train"],
        data["X_val"],
        data["X_test"],
        data["y_train"],
        data["y_val"],
        data["y_test"],
        data["feature_names"].tolist(),
    )


if __name__ == "__main__":
    run_preprocessing()
