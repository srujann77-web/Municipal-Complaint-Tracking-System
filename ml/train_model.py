"""
Trains the complaint-resolution model. This is the notebook (MML-Smart_Complaint_System.ipynb)
turned into a reusable script: same synthetic dataset, same delay rule, same three models.

Run:  python -m ml.train_model
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")
METRICS_PATH = os.path.join(HERE, "metrics.json")

FEATURES = ["Complaint_Type", "Area_Type", "Severity", "Weather",
            "Department_Load", "Staff_Available", "Distance_km", "Time_To_Assign_hr"]

# Same codes sklearn's LabelEncoder produced in the notebook (alphabetical order).
# Fixed maps keep training and live prediction consistent.
ENCODERS = {
    "Complaint_Type": {"Drainage": 0, "Electricity": 1, "Garbage": 2, "Road": 3, "Water": 4},
    "Area_Type": {"Rural": 0, "Semi-Urban": 1, "Urban": 2},
    "Severity": {"High": 0, "Low": 1, "Medium": 2},
    "Weather": {"Normal": 0, "Rainy": 1},
}


def generate_dataset(n=5000, seed=42):
    """Synthetic municipal complaints, generated exactly as in the notebook."""
    np.random.seed(seed)
    data = pd.DataFrame({
        "Complaint_Type": np.random.choice(["Garbage", "Water", "Road", "Electricity", "Drainage"], n),
        "Area_Type": np.random.choice(["Urban", "Semi-Urban", "Rural"], n),
        "Severity": np.random.choice(["Low", "Medium", "High"], n),
        "Weather": np.random.choice(["Normal", "Rainy"], n),
        "Department_Load": np.random.randint(5, 50, n),
        "Staff_Available": np.random.randint(3, 20, n),
        "Distance_km": np.round(np.random.uniform(0.5, 15, n), 2),
        "Time_To_Assign_hr": np.round(np.random.uniform(1, 24, n), 1),
    })
    delay_score = (
        (data["Severity"] == "Low") * 2 +
        (data["Area_Type"] == "Rural") * 2 +
        (data["Weather"] == "Rainy") * 2 +
        (data["Department_Load"] > 30) * 2 +
        (data["Staff_Available"] < 8) * 2 +
        (data["Distance_km"] > 8) * 1 +
        (data["Time_To_Assign_hr"] > 12) * 2
    )
    data["Resolved_Within_3Days"] = np.where(delay_score >= 6, 0, 1)
    return data


def encode(df):
    out = df.copy()
    for col, mapping in ENCODERS.items():
        out[col] = out[col].map(mapping)
    return out[FEATURES]


def _scores(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "map": average_precision_score(y_true, y_prob),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def train(save=True):
    data = generate_dataset()
    X = encode(data.drop(columns="Resolved_Within_3Days"))
    y = data["Resolved_Within_3Days"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=200),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = _scores(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])

    rf = models["Random Forest"]
    report = {
        "models": results,
        "selected_model": "Random Forest",
        "feature_importance": dict(sorted(
            zip(FEATURES, (float(v) for v in rf.feature_importances_)), key=lambda kv: -kv[1])),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    if save:
        joblib.dump(rf, MODEL_PATH)
        with open(METRICS_PATH, "w") as fh:
            json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    rep = train()
    for name, m in rep["models"].items():
        print(f"{name:20s} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
              f"rec={m['recall']:.3f} f1={m['f1']:.3f} auc={m['roc_auc']:.4f}")
    print("Saved:", MODEL_PATH)
