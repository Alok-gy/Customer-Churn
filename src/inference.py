"""Lightweight, low-latency model loading and inference helpers."""

from __future__ import annotations

import joblib
import numpy as np

from src.config import ANN_MODEL_PATH, ML_MODEL_FILES


class FastKerasModel:
    """Wrap a Keras model with a warmed-up tf.function for ~1ms interactive inference."""

    def __init__(self, keras_model) -> None:
        import tensorflow as tf

        self.model = keras_model
        input_shape = self.model.input_shape
        n_features = int(input_shape[-1]) if input_shape and input_shape[-1] else 33
        self._infer = tf.function(
            lambda x: self.model(x, training=False),
            input_signature=[tf.TensorSpec(shape=(None, n_features), dtype=tf.float32)],
        )
        # Warm up the dynamic-batch graph once at load time.
        _ = self._infer(np.zeros((1, n_features), dtype=np.float32))

    def predict_proba_positive(self, X: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(X, dtype=np.float32)
        return self._infer(x_arr).numpy().ravel()


def load_all_models(fast_interactive: bool = True) -> dict[str, object]:
    """Load classical ML models and the TensorFlow ANN."""
    models: dict[str, object] = {}
    for name, path in ML_MODEL_FILES.items():
        if path.exists():
            mdl = joblib.load(path)
            if fast_interactive and hasattr(mdl, "set_params") and "n_jobs" in mdl.get_params():
                mdl.set_params(n_jobs=1)
            models[name] = mdl

    if ANN_MODEL_PATH.exists():
        from tensorflow import keras

        keras_model = keras.models.load_model(ANN_MODEL_PATH, compile=False)
        models["TensorFlow ANN"] = FastKerasModel(keras_model) if fast_interactive else keras_model
    return models


def predict_positive_proba(model: object, X: np.ndarray) -> np.ndarray:
    """Return 1D positive-class probabilities for sklearn, xgboost, or Keras models."""
    if isinstance(model, FastKerasModel):
        return model.predict_proba_positive(X)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model(np.asarray(X, dtype=np.float32), training=False).numpy().ravel()
