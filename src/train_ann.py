"""Build and train the TensorFlow/Keras Artificial Neural Network (ANN)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.config import ANN_MODEL_PATH, RANDOM_STATE, REPORTS_DIR, ensure_directories
from src.preprocess import compute_balanced_weights, load_splits


def build_ann_model(input_dim: int) -> keras.Model:
    """Construct a regularized tabular MLP for binary churn classification."""
    l2_reg = regularizers.l2(1e-4)
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="customer_features"),
            layers.Dense(64, activation="relu", kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.Dropout(0.30),
            layers.Dense(32, activation="relu", kernel_regularizer=l2_reg),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            layers.Dense(16, activation="relu", kernel_regularizer=l2_reg),
            layers.Dense(1, activation="sigmoid", name="churn_probability"),
        ],
        name="TelcoChurnANN",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.AUC(name="pr_auc", curve="PR"),
            "accuracy",
        ],
    )
    return model


def plot_training_history(history: keras.callbacks.History) -> None:
    """Save loss and ROC-AUC learning curves to reports/ann_training_history.png."""
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, hist["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, hist["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("ANN Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, hist["roc_auc"], label="Train ROC-AUC", linewidth=2)
    axes[1].plot(epochs, hist["val_roc_auc"], label="Val ROC-AUC", linewidth=2)
    axes[1].set_title("ANN ROC-AUC Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "ann_training_history.png", dpi=150)
    plt.close(fig)


def train_ann_model(epochs: int = 80, batch_size: int = 64) -> tuple[keras.Model, keras.callbacks.History]:
    """Train the TensorFlow ANN with class weights, early stopping, and checkpointing."""
    ensure_directories()
    keras.utils.set_random_seed(RANDOM_STATE)

    X_train, X_val, _, y_train, y_val, _, _ = load_splits()
    class_weights = compute_balanced_weights(y_train)

    model = build_ann_model(input_dim=X_train.shape[1])

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_roc_auc",
            mode="max",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ANN_MODEL_PATH),
            monitor="val_roc_auc",
            mode="max",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    plot_training_history(history)
    best_val_auc = max(history.history["val_roc_auc"])
    print(f"[TensorFlow ANN] Best Val ROC-AUC: {best_val_auc:.4f} -> Saved to {ANN_MODEL_PATH}")
    return model, history


if __name__ == "__main__":
    train_ann_model()
