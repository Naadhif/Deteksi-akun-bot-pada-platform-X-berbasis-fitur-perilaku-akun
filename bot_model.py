"""Feature engineering and NumPy feedforward neural network for bot detection.

The network is trained with binary cross-entropy and explicit backpropagation
(Adam gradient updates). Feature order follows the accompanying article:
[Rrt, Dm, As, Verified].
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

FEATURE_NAMES = ["Rrt", "Dm", "As", "Verified"]
RAW_FEATURE_COLUMNS = ["Retweet Count", "Mention Count", "Follower Count", "Verified"]
TARGET_COLUMN = "Bot Label"


def _to_bool_numeric(series: pd.Series) -> pd.Series:
    """Convert booleans or common boolean strings to 0/1 numeric values."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    mapping = {
        "true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
        "yes": 1.0, "no": 0.0, "ya": 1.0, "tidak": 0.0,
    }
    converted = series.astype(str).str.strip().str.lower().map(mapping)
    # Also accept values which are already numeric.
    numeric = pd.to_numeric(series, errors="coerce")
    return converted.fillna(numeric)


def prepare_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return validated source columns in article terminology."""
    required = ["Retweet Count", "Mention Count", "Follower Count", "Verified"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing))

    out = pd.DataFrame(index=df.index)
    for col in ["Retweet Count", "Mention Count", "Follower Count"]:
        out[col] = pd.to_numeric(df[col], errors="coerce")
    out["Verified"] = _to_bool_numeric(df["Verified"])

    for col in ["Retweet Count", "Mention Count", "Follower Count"]:
        if (out[col].dropna() < 0).any():
            raise ValueError(f"Kolom {col} mengandung nilai negatif.")
    if ((out["Verified"].dropna() < 0) | (out["Verified"].dropna() > 1)).any():
        raise ValueError("Kolom Verified harus bernilai True/False atau 1/0.")
    return out


def fit_preprocessor(train_raw: pd.DataFrame) -> Dict:
    """Learn imputing and min-max parameters from training data only."""
    medians = {}
    for col in ["Retweet Count", "Mention Count", "Follower Count"]:
        med = train_raw[col].median()
        medians[col] = float(med if pd.notna(med) else 0.0)
    verified_mode = train_raw["Verified"].mode(dropna=True)
    medians["Verified"] = float(verified_mode.iloc[0]) if len(verified_mode) else 0.0

    completed = train_raw.copy()
    for col, value in medians.items():
        completed[col] = completed[col].fillna(value)
    features = engineer_features(completed)
    mins = features.min(axis=0).to_numpy(dtype=float)
    maxs = features.max(axis=0).to_numpy(dtype=float)
    return {
        "medians": medians,
        "feature_names": FEATURE_NAMES,
        "min": mins.tolist(),
        "max": maxs.tolist(),
    }


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Calculate the four features exactly as specified in the article."""
    retweet = raw["Retweet Count"].astype(float)
    mention = raw["Mention Count"].astype(float)
    follower = raw["Follower Count"].astype(float)
    verified = raw["Verified"].astype(float)
    rrt = retweet / (follower + 1.0)
    dm = mention / (follower + 1.0)
    activity = (rrt + dm + verified) / 3.0
    return pd.DataFrame({
        "Rrt": rrt,
        "Dm": dm,
        "As": activity,
        "Verified": verified,
    }, index=raw.index)


def transform_features(df: pd.DataFrame, preprocessor: Dict) -> np.ndarray:
    raw = prepare_raw_columns(df)
    for col, value in preprocessor["medians"].items():
        raw[col] = raw[col].fillna(float(value))
    features = engineer_features(raw)[FEATURE_NAMES]
    mins = np.asarray(preprocessor["min"], dtype=float)
    maxs = np.asarray(preprocessor["max"], dtype=float)
    ranges = maxs - mins
    ranges[ranges == 0] = 1.0
    scaled = (features.to_numpy(dtype=float) - mins) / ranges
    # Standard Min-Max transform is not clipped: unseen validation/test values
    # may legitimately map slightly below 0 or above 1.
    return scaled.astype(np.float32)


class BackpropMLP:
    """Small feedforward ANN with explicit backpropagation and Adam updates."""
    def __init__(self, input_dim: int = 4, hidden1: int = 32, hidden2: int = 16,
                 learning_rate: float = 0.001, seed: int = 42):
        self.learning_rate = learning_rate
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, np.sqrt(2 / input_dim), (input_dim, hidden1)).astype(np.float32),
            "b1": np.zeros((1, hidden1), dtype=np.float32),
            "W2": rng.normal(0, np.sqrt(2 / hidden1), (hidden1, hidden2)).astype(np.float32),
            "b2": np.zeros((1, hidden2), dtype=np.float32),
            "W3": rng.normal(0, np.sqrt(1 / hidden2), (hidden2, 1)).astype(np.float32),
            "b3": np.zeros((1, 1), dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step = 0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -40, 40)
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, X: np.ndarray):
        p = self.params
        z1 = X @ p["W1"] + p["b1"]
        a1 = np.maximum(0, z1)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(0, z2)
        z3 = a2 @ p["W3"] + p["b3"]
        yhat = self._sigmoid(z3)
        cache = (X, z1, a1, z2, a2, yhat)
        return yhat, cache

    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        outputs = []
        for start in range(0, len(X), batch_size):
            p, _ = self.forward(X[start:start + batch_size])
            outputs.append(p.reshape(-1))
        return np.concatenate(outputs) if outputs else np.array([], dtype=float)

    def _adam_update(self, grads: Dict[str, np.ndarray]):
        self.step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for key, grad in grads.items():
            self.m[key] = beta1 * self.m[key] + (1 - beta1) * grad
            self.v[key] = beta2 * self.v[key] + (1 - beta2) * (grad * grad)
            m_hat = self.m[key] / (1 - beta1 ** self.step)
            v_hat = self.v[key] / (1 - beta2 ** self.step)
            self.params[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    def train_batch(self, X: np.ndarray, y: np.ndarray):
        y = y.reshape(-1, 1).astype(np.float32)
        yhat, (x, z1, a1, z2, a2, p) = self.forward(X)
        n = max(1, len(X))
        # BCE + sigmoid gives dz3 = (p - y) / n.
        dz3 = (p - y) / n
        grads = {
            "W3": a2.T @ dz3,
            "b3": np.sum(dz3, axis=0, keepdims=True),
        }
        da2 = dz3 @ self.params["W3"].T
        dz2 = da2 * (z2 > 0)
        grads["W2"] = a1.T @ dz2
        grads["b2"] = np.sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (z1 > 0)
        grads["W1"] = x.T @ dz1
        grads["b1"] = np.sum(dz1, axis=0, keepdims=True)
        self._adam_update(grads)
        eps = 1e-7
        return float(-np.mean(y * np.log(p + eps) + (1-y) * np.log(1-p + eps)))

    def save(self, path: Path):
        np.savez(path, **self.params)

    @classmethod
    def load(cls, path: Path):
        data = np.load(path)
        model = cls()
        model.params = {k: data[k].astype(np.float32) for k in data.files}
        return model


def load_preprocessor(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
