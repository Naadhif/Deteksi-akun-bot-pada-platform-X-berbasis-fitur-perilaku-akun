"""Train the Backpropagation ANN and Logistic Regression/Random Forest baselines."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, roc_auc_score, confusion_matrix,
                             roc_curve)
from sklearn.model_selection import train_test_split

from bot_model import (BackpropMLP, prepare_raw_columns, fit_preprocessor,
                       transform_features, TARGET_COLUMN)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def metrics_for(y_true, probabilities, threshold=0.5):
    y_pred = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[1, 0]).tolist(),
    }


def select_threshold_youden(y_true, probabilities):
    """Select the operating threshold on validation data using Youden J.

    This avoids a pathological all-positive threshold when validation F1 is
    maximized on a near-random, almost balanced dataset.
    """
    fpr, tpr, thresholds = roc_curve(y_true, probabilities)
    valid = np.isfinite(thresholds)
    if not np.any(valid):
        return 0.5
    j_stat = tpr[valid] - fpr[valid]
    best = np.flatnonzero(j_stat == np.max(j_stat))
    candidates = thresholds[valid][best]
    # For ties, choose the threshold closest to the conventional 0.5 cutoff.
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def train_ann(X_train, y_train, X_val, y_val, seed=42, epochs=120, batch_size=256, patience=15):
    model = BackpropMLP(seed=seed)
    rng = np.random.default_rng(seed)
    best_loss = float("inf")
    best_params = None
    wait = 0
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(X_train))
        train_losses = []
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            train_losses.append(model.train_batch(X_train[idx], y_train[idx]))
        val_prob = model.predict_proba(X_val)
        eps = 1e-7
        val_loss = float(-np.mean(y_val * np.log(val_prob + eps) + (1-y_val) * np.log(1-val_prob + eps)))
        history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_params = {k: v.copy() for k, v in model.params.items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break
    if best_params:
        model.params = best_params
    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "dataset" / "twitter_bot_detection.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=120)
    args = parser.parse_args()

    started = time.time()
    df = pd.read_csv(args.data)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset harus mempunyai kolom '{TARGET_COLUMN}'.")
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    valid = y.isin([0, 1])
    df, y = df.loc[valid].copy(), y.loc[valid].astype(int).to_numpy()
    if len(df) < 100:
        raise ValueError("Dataset terlalu kecil untuk eksperimen ini.")

    # Stratified 70/15/15: first hold out 30%, then split that equally.
    indices = np.arange(len(df))
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=args.seed, stratify=y)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=args.seed, stratify=y[temp_idx])
    raw_all = prepare_raw_columns(df)
    preprocessor = fit_preprocessor(raw_all.iloc[train_idx])
    X_all = transform_features(df, preprocessor)
    X_train, X_val, X_test = X_all[train_idx], X_all[val_idx], X_all[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    ann, history = train_ann(X_train, y_train, X_val, y_val, seed=args.seed, epochs=args.epochs)
    val_prob = ann.predict_proba(X_val)
    threshold = select_threshold_youden(y_val, val_prob)
    ann_test_prob = ann.predict_proba(X_test)
    ann_metrics = metrics_for(y_test, ann_test_prob, threshold)
    ann_metrics["threshold"] = threshold

    # Baselines receive the same four normalized features and data subsets.
    logistic = LogisticRegression(max_iter=1000, random_state=args.seed)
    logistic.fit(X_train, y_train)
    lr_val_prob = logistic.predict_proba(X_val)[:, 1]
    lr_threshold = select_threshold_youden(y_val, lr_val_prob)
    lr_test_prob = logistic.predict_proba(X_test)[:, 1]
    lr_metrics = metrics_for(y_test, lr_test_prob, lr_threshold)
    lr_metrics["threshold"] = lr_threshold

    forest = RandomForestClassifier(n_estimators=300, random_state=args.seed, n_jobs=-1,
                                    min_samples_leaf=2, max_features="sqrt")
    forest.fit(X_train, y_train)
    rf_val_prob = forest.predict_proba(X_val)[:, 1]
    rf_threshold = select_threshold_youden(y_val, rf_val_prob)
    rf_test_prob = forest.predict_proba(X_test)[:, 1]
    rf_metrics = metrics_for(y_test, rf_test_prob, rf_threshold)
    rf_metrics["threshold"] = rf_threshold

    ann.save(ARTIFACTS / "backprop_model.npz")
    with open(ARTIFACTS / "preprocessor.json", "w", encoding="utf-8") as f:
        json.dump(preprocessor, f, indent=2)
    metadata = {
        "model_name": "Feedforward ANN - Backpropagation",
        "architecture": {"input": 4, "hidden_layer_1": 32, "hidden_layer_2": 16, "output": 1,
                         "hidden_activation": "ReLU", "output_activation": "Sigmoid",
                         "loss": "Binary Cross-Entropy", "optimizer": "Adam (gradient-based backpropagation)"},
        "feature_names": ["Rrt", "Dm", "As", "Verified"],
        "decision_threshold": threshold,
        "random_state": args.seed,
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "class_mapping": {"0": "Manusia / Non-bot", "1": "Bot"},
        "best_epoch": min(history, key=lambda x: x["val_loss"])["epoch"],
        "training_seconds": round(time.time() - started, 2),
    }
    with open(ARTIFACTS / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    results = {
        "dataset": {"rows": len(df), "bot": int((y == 1).sum()), "human": int((y == 0).sum()),
                    "duplicate_user_id": int(df["User ID"].duplicated().sum()) if "User ID" in df else None},
        "split": metadata["split"],
        "backpropagation": ann_metrics,
        "logistic_regression": lr_metrics,
        "random_forest": rf_metrics,
        "training_history": history,
    }
    with open(ARTIFACTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    # Save predictions for reproducibility and further analysis.
    pd.DataFrame({"Bot_Label_Actual": y_test,
                  "Probability_Bot_Backprop": ann_test_prob,
                  "Prediction_Backprop": (ann_test_prob >= threshold).astype(int),
                  "Probability_Bot_Logistic": lr_test_prob,
                  "Probability_Bot_RandomForest": rf_test_prob}).to_csv(ARTIFACTS / "test_predictions.csv", index=False)

    print(json.dumps({"metadata": metadata,
                      "results": {k: v for k, v in results.items() if k not in ["training_history"]}}, indent=2))

if __name__ == "__main__":
    main()
