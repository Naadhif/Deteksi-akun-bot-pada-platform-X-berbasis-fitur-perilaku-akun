from __future__ import annotations
import json, os, uuid
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score, roc_auc_score

from bot_model import BackpropMLP, load_preprocessor, transform_features

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "ganti-kunci-rahasia-untuk-deployment")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024


def load_artifacts():
    required = [ARTIFACTS / "backprop_model.npz", ARTIFACTS / "preprocessor.json", ARTIFACTS / "metadata.json", ARTIFACTS / "metrics.json"]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise RuntimeError("Artefak model belum tersedia. Jalankan train_model.py terlebih dahulu: " + ", ".join(missing))
    model = BackpropMLP.load(ARTIFACTS / "backprop_model.npz")
    prep = load_preprocessor(ARTIFACTS / "preprocessor.json")
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    return model, prep, metadata, metrics


MODEL, PREPROCESSOR, METADATA, METRICS = load_artifacts()


def get_probability(df: pd.DataFrame):
    X = transform_features(df, PREPROCESSOR)
    return MODEL.predict_proba(X)


def safe_metric_metrics(y_true, probability, threshold):
    if len(np.unique(y_true)) < 2:
        return None
    pred = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
    }


@app.route("/")
def index():
    return render_template("index.html", metadata=METADATA, metrics=METRICS,
                           model_metrics=METRICS["backpropagation"])


@app.route("/predict", methods=["POST"])
def predict():
    try:
        row = {
            "Retweet Count": float(request.form.get("retweet_count", "")),
            "Mention Count": float(request.form.get("mention_count", "")),
            "Follower Count": float(request.form.get("follower_count", "")),
            "Verified": request.form.get("verified", "0"),
        }
        for col in ["Retweet Count", "Mention Count", "Follower Count"]:
            if row[col] < 0:
                raise ValueError(f"{col} tidak boleh negatif.")
        if not all(np.isfinite([row["Retweet Count"], row["Mention Count"], row["Follower Count"]])):
            raise ValueError("Nilai input harus berupa angka yang valid.")
        probability = float(get_probability(pd.DataFrame([row]))[0])
        threshold = float(METADATA["decision_threshold"])
        is_bot = probability >= threshold
        result = {
            "label": "BOT" if is_bot else "MANUSIA / NON-BOT",
            "is_bot": bool(is_bot),
            "probability": probability,
            "threshold": threshold,
            "confidence": probability if is_bot else 1-probability,
            "features": {
                "Rrt": row["Retweet Count"] / (row["Follower Count"] + 1),
                "Dm": row["Mention Count"] / (row["Follower Count"] + 1),
                "As": (row["Retweet Count"] / (row["Follower Count"] + 1) + row["Mention Count"] / (row["Follower Count"] + 1) + float(row["Verified"] in ["1", "True", "true", "on"])) / 3,
            },
        }
        return render_template("predict_result.html", result=result)
    except (ValueError, TypeError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("index") + "#single-prediction")


@app.route("/batch", methods=["POST"])
def batch_predict():
    upload = request.files.get("dataset")
    if not upload or not upload.filename:
        flash("Pilih file CSV terlebih dahulu.", "error")
        return redirect(url_for("index") + "#batch-prediction")
    if not upload.filename.lower().endswith(".csv"):
        flash("Format file harus CSV.", "error")
        return redirect(url_for("index") + "#batch-prediction")
    try:
        df = pd.read_csv(upload)
        if len(df) == 0:
            raise ValueError("File CSV tidak memiliki baris data.")
        probabilities = get_probability(df)
        threshold = float(METADATA["decision_threshold"])
        predictions = (probabilities >= threshold).astype(int)
        output = df.copy()
        output["Probability_Bot"] = probabilities
        output["Prediction_Label"] = np.where(predictions == 1, "Bot", "Manusia / Non-bot")
        output["Prediction_Code"] = predictions
        eval_metrics = None
        if "Bot Label" in df.columns:
            y = pd.to_numeric(df["Bot Label"], errors="coerce")
            mask = y.isin([0, 1])
            if mask.sum() > 0:
                eval_metrics = safe_metric_metrics(y[mask].astype(int).to_numpy(), probabilities[mask.to_numpy()], threshold)
        filename = f"hasil_prediksi_{uuid.uuid4().hex[:10]}.csv"
        output.to_csv(OUTPUTS / filename, index=False)
        preview = output.head(12).where(pd.notna(output.head(12)), "").to_dict(orient="records")
        summary = {
            "total": len(output),
            "bot": int((predictions == 1).sum()),
            "human": int((predictions == 0).sum()),
            "filename": filename,
            "evaluation": eval_metrics,
        }
        return render_template("batch_result.html", summary=summary, preview=preview,
                               columns=list(output.columns), threshold=threshold)
    except Exception as exc:
        flash(f"CSV tidak dapat diproses: {exc}", "error")
        return redirect(url_for("index") + "#batch-prediction")


@app.route("/download/<filename>")
def download(filename):
    # Serve only files placed in the dedicated outputs directory.
    if Path(filename).name != filename or not filename.endswith(".csv"):
        flash("Nama file tidak valid.", "error")
        return redirect(url_for("index"))
    return send_from_directory(OUTPUTS, filename, as_attachment=True)


@app.errorhandler(413)
def too_large(_error):
    flash("Ukuran file terlalu besar. Maksimum 32 MB.", "error")
    return redirect(url_for("index") + "#batch-prediction")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
