"""
app.py
-------
Flask REST API that serves the trained placement-prediction model.

Endpoints:
    GET  /api/health              -> service health check
    GET  /api/feature-importance  -> feature importance for the UI chart
    GET  /api/metrics             -> model evaluation metrics
    POST /api/predict             -> run a prediction for a student profile

Run:
    python app.py
    (serves on http://localhost:5000)
"""

import json
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
FEATURE_IMPORTANCE_PATH = os.path.join(BASE_DIR, "feature_importance.json")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

FEATURES = [
    "cgpa",
    "internships",
    "projects",
    "certifications",
    "aptitude_score",
    "communication_skill",
    "backlogs",
]

FEATURE_BOUNDS = {
    "cgpa": (5.0, 10.0),
    "internships": (0, 6),
    "projects": (0, 10),
    "certifications": (0, 8),
    "aptitude_score": (0, 100),
    "communication_skill": (1, 10),
    "backlogs": (0, 10),
}

app = Flask(__name__)
CORS(app)

model = joblib.load(MODEL_PATH)

with open(FEATURE_IMPORTANCE_PATH) as f:
    feature_importance = json.load(f)

with open(METRICS_PATH) as f:
    model_metrics = json.load(f)


def validate_payload(data):
    errors = []
    values = {}
    for feature in FEATURES:
        if feature not in data:
            errors.append(f"Missing field: {feature}")
            continue
        try:
            value = float(data[feature])
        except (TypeError, ValueError):
            errors.append(f"Field '{feature}' must be a number")
            continue
        lo, hi = FEATURE_BOUNDS[feature]
        if value < lo or value > hi:
            errors.append(f"Field '{feature}' must be between {lo} and {hi}")
            continue
        values[feature] = value
    return values, errors


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/api/feature-importance", methods=["GET"])
def get_feature_importance():
    return jsonify(feature_importance)


@app.route("/api/metrics", methods=["GET"])
def get_metrics():
    return jsonify(model_metrics)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    values, errors = validate_payload(data)
    if errors:
        return jsonify({"errors": errors}), 400

    row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    proba = model.predict_proba(row)[0]
    placed_probability = float(proba[1])
    prediction = "Placed" if placed_probability >= 0.5 else "Not Placed"

    if placed_probability >= 0.75:
        verdict = "Strong placement readiness"
    elif placed_probability >= 0.5:
        verdict = "Good chance, room to improve"
    elif placed_probability >= 0.3:
        verdict = "Needs improvement in key areas"
    else:
        verdict = "Significant gaps to address"

    return jsonify(
        {
            "prediction": prediction,
            "placed_probability": round(placed_probability, 4),
            "not_placed_probability": round(1 - placed_probability, 4),
            "verdict": verdict,
            "input": values,
        }
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
