"""
Train a predictive maintenance model on synthetic sensor data.

The model predicts whether a CVD reactor will fail within the next 24 hours
based on 4 sensor readings. This is a binary classification problem.

Run once before starting the API:
    python -m analytics.train

Saves model to data/failure_model.joblib
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

RANDOM_SEED = 42
MODEL_PATH = Path("data/failure_model.joblib")


def generate_training_data(n_samples: int = 5000) -> pd.DataFrame:
    """
    Synthetic sensor data. In production you'd load from Azure Data Lake / Fabric.

    Failure is triggered when the reactor runs hot + high pressure + long since maintenance.
    This reflects real CVD physics: thermal stress + gas buildup → chamber failure.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    temp = rng.normal(1100, 80, n_samples)          # °C, normal ~1100
    pressure = rng.normal(30, 10, n_samples)         # mTorr
    gas_flow = rng.normal(600, 100, n_samples)       # sccm
    hours_maint = rng.integers(0, 3000, n_samples)   # hours since maintenance

    # Failure rule (domain-informed, not arbitrary)
    failure_score = (
        (temp - 1100) / 80             # z-score of temperature
        + (pressure - 30) / 10         # z-score of pressure
        + (hours_maint - 1500) / 500   # maintenance age factor
        + rng.normal(0, 0.3, n_samples)  # noise
    )
    failed = (failure_score > 1.5).astype(int)

    return pd.DataFrame(
        {
            "temperature_celsius": temp,
            "pressure_mtorr": pressure,
            "gas_flow_sccm": gas_flow,
            "hours_since_maintenance": hours_maint,
            "failed": failed,
        }
    )


def train():
    print("Generating synthetic training data...")
    df = generate_training_data()
    print(f"  Samples: {len(df)}, failure rate: {df['failed'].mean():.1%}")

    X = df.drop("failed", axis=1)
    y = df["failed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    # Pipeline = scaler + model, serialized as one object
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=200, max_depth=4, random_state=RANDOM_SEED
                ),
            ),
        ]
    )

    print("Training GradientBoostingClassifier...")
    model.fit(X_train, y_train)

    print("\nEvaluation on test set:")
    print(classification_report(y_test, model.predict(X_test)))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    train()
