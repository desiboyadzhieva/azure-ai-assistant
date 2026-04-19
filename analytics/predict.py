"""Inference wrapper for the trained failure prediction model."""

import joblib
import numpy as np
from pathlib import Path

MODEL_PATH = Path("data/failure_model.joblib")
_model = None


def _load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run: python -m analytics.train"
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_failure(
    temperature_celsius: float,
    pressure_mtorr: float,
    gas_flow_sccm: float,
    hours_since_maintenance: int,
) -> dict:
    model = _load_model()
    X = np.array([[temperature_celsius, pressure_mtorr, gas_flow_sccm, hours_since_maintenance]])
    prob = model.predict_proba(X)[0][1]  # probability of failure class

    if prob < 0.3:
        risk, action = "LOW", "Continue normal operations. Next scheduled check as planned."
    elif prob < 0.65:
        risk, action = "MEDIUM", "Inspect reactor within 48 hours. Check gas lines and heater calibration."
    else:
        risk, action = "HIGH", "STOP production. Perform full maintenance before next run."

    return {"risk": risk, "probability": float(prob), "action": action}
