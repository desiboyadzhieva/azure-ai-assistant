import pytest
from analytics.predict import predict_failure
from analytics.train import train
from pathlib import Path


@pytest.fixture(scope="session", autouse=True)
def trained_model():
    """Train model once before all tests in this session."""
    if not Path("data/failure_model.joblib").exists():
        train()


def test_low_risk():
    result = predict_failure(
        temperature_celsius=1050,
        pressure_mtorr=25,
        gas_flow_sccm=600,
        hours_since_maintenance=100,
    )
    assert result["risk"] == "LOW"
    assert result["probability"] < 0.3


def test_high_risk():
    result = predict_failure(
        temperature_celsius=1400,
        pressure_mtorr=80,
        gas_flow_sccm=600,
        hours_since_maintenance=2800,
    )
    assert result["risk"] == "HIGH"
    assert result["probability"] >= 0.65


def test_result_structure():
    result = predict_failure(1100, 30, 600, 500)
    assert "risk" in result
    assert "probability" in result
    assert "action" in result
    assert result["risk"] in ("LOW", "MEDIUM", "HIGH")
    assert 0.0 <= result["probability"] <= 1.0
