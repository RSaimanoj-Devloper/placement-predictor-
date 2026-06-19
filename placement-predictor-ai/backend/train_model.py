"""
train_model.py
----------------
Generates a realistic synthetic dataset of student academic/skill profiles
and trains a RandomForestClassifier to predict campus placement likelihood.

Run:
    python train_model.py

Outputs:
    dataset.csv              -> the generated training data
    model.pkl                -> trained scikit-learn pipeline (scaler + model)
    feature_importance.json  -> feature importances for the frontend chart
    metrics.json              -> accuracy / precision / recall for the README
"""

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

RANDOM_STATE = 42
N_SAMPLES = 1200

FEATURES = [
    "cgpa",
    "internships",
    "projects",
    "certifications",
    "aptitude_score",
    "communication_skill",
    "backlogs",
]


def generate_dataset(n=N_SAMPLES, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)

    cgpa = np.clip(rng.normal(7.4, 0.9, n), 5.0, 10.0)
    internships = rng.poisson(1.1, n).clip(0, 4)
    projects = rng.poisson(2.2, n).clip(0, 8)
    certifications = rng.poisson(1.4, n).clip(0, 6)
    aptitude_score = np.clip(rng.normal(68, 14, n), 20, 100)
    communication_skill = np.clip(rng.normal(6.5, 1.8, n), 1, 10)
    backlogs = rng.poisson(0.5, n).clip(0, 5)

    # Weighted "true" propensity score that drives the label.
    score = (
        0.85 * (cgpa - 5) / 5
        + 0.55 * np.tanh(internships / 2)
        + 0.45 * np.tanh(projects / 3)
        + 0.30 * np.tanh(certifications / 2)
        + 0.60 * (aptitude_score - 20) / 80
        + 0.40 * (communication_skill - 1) / 9
        - 0.70 * np.tanh(backlogs / 2)
    )

    # Convert to a probability with a logistic squash + a little noise, then sample label.
    noise = rng.normal(0, 0.05, n)
    prob = 1 / (1 + np.exp(-(7.5 * (score - 1.55) + noise)))
    placed = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "cgpa": np.round(cgpa, 2),
            "internships": internships,
            "projects": projects,
            "certifications": certifications,
            "aptitude_score": np.round(aptitude_score, 1),
            "communication_skill": np.round(communication_skill, 1),
            "backlogs": backlogs,
            "placed": placed,
        }
    )
    return df


def main():
    df = generate_dataset()
    df.to_csv("dataset.csv", index=False)
    print(f"Generated dataset.csv with {len(df)} rows "
          f"({df['placed'].mean()*100:.1f}% placed)")

    X = df[FEATURES]
    y = df["placed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=4,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1_score": round(f1_score(y_test, preds), 4),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    print("Test metrics:", metrics)

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    importances = pipeline.named_steps["model"].feature_importances_
    feature_importance = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(FEATURES, importances), key=lambda x: x[1], reverse=True
        )
    }
    with open("feature_importance.json", "w") as f:
        json.dump(feature_importance, f, indent=2)
    print("Feature importance:", feature_importance)

    joblib.dump(pipeline, "model.pkl")
    print("Saved trained pipeline to model.pkl")


if __name__ == "__main__":
    main()
