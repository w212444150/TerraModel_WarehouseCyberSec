"""
Shared deep-learning helpers for TerraModel Agent 1 and Agent 3.

One small Keras MLP, one standardizer, one honest evaluation routine. No seed is
fixed, so weight initialization and training order change every run and the
reported numbers move run to run instead of staying static.
"""
from __future__ import annotations

import os

# Keep TensorFlow quiet and deterministic-free on import.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


def build_mlp(input_dim: int):
    """A small feedforward network for binary attack detection."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="pr_auc", curve="PR")],
    )
    return model


def class_weights(y: np.ndarray) -> dict:
    """Balance the two classes so the minority class is not ignored."""
    y = np.asarray(y).astype(int)
    n = len(y)
    pos = int(y.sum())
    neg = n - pos
    if pos == 0 or neg == 0:
        return {0: 1.0, 1: 1.0}
    return {0: n / (2.0 * neg), 1: n / (2.0 * pos)}


def fit_detector(X_train, y_train, X_val, y_val, epochs: int = 120, batch_size: int = 64):
    """Standardize, train with early stopping, return (model, scaler, epochs_run)."""
    from tensorflow import keras

    scaler = StandardScaler().fit(X_train)
    Xtr = scaler.transform(X_train)
    Xva = scaler.transform(X_val)

    model = build_mlp(Xtr.shape[1])
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True,
    )
    hist = model.fit(
        Xtr, y_train,
        validation_data=(Xva, y_val),
        epochs=epochs, batch_size=batch_size,
        class_weight=class_weights(y_train),
        callbacks=[stop], verbose=0,
    )
    return model, scaler, len(hist.history["loss"])


def evaluate(model, scaler, X, y, threshold: float = 0.5) -> dict:
    """Return the standard metric set at a fixed probability threshold."""
    proba = model.predict(scaler.transform(X), verbose=0).ravel()
    pred = (proba >= threshold).astype(int)
    y = np.asarray(y).astype(int)
    return {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)) if len(set(y)) > 1 else 0.0,
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "threshold": threshold,
    }


def predict_proba(model, scaler, X) -> np.ndarray:
    """Attack probability for each row, as a 1-D array."""
    return model.predict(scaler.transform(X), verbose=0).ravel()
