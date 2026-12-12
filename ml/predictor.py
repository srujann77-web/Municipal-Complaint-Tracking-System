"""Runtime wrapper around the trained Random Forest (the 'decision-support layer')."""
import json
import os

import joblib
import pandas as pd

from . import train_model as tm

_model = None


def get_model():
    global _model
    if _model is None:
        try:
            _model = joblib.load(tm.MODEL_PATH)
        except Exception:          # missing file, or saved with a different scikit-learn version
            tm.train()
            _model = joblib.load(tm.MODEL_PATH)
    return _model


def reload_model():
    global _model
    _model = None
    return get_model()


def metrics():
    if not os.path.exists(tm.METRICS_PATH):
        tm.train()
    with open(tm.METRICS_PATH) as fh:
        return json.load(fh)


def predict_on_time(category, area, severity, weather, load, staff, distance_km, assign_hr):
    """Probability (0-1) that the complaint is resolved within 3 days."""
    row = pd.DataFrame([{
        "Complaint_Type": category, "Area_Type": area, "Severity": severity, "Weather": weather,
        "Department_Load": load, "Staff_Available": staff,
        "Distance_km": distance_km, "Time_To_Assign_hr": assign_hr,
    }])
    X = tm.encode(row)
    return float(get_model().predict_proba(X)[0, 1])


def priority_for(prob_on_time):
    """Decision engine: delay likely -> High priority ticket, otherwise Normal."""
    return "High" if prob_on_time < 0.5 else "Normal"
