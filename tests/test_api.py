"""Test prediction, metadata endpoints and input validation."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client():
    with TestClient(app) as client:
        yield client


def test_health_and_version(client):
    health = client.get("/health")
    version = client.get("/version")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert version.status_code == 200
    assert version.json()["model_name"] == "iris-classifier"
    assert version.json()["release_status"] == "candidate_api_check"
    assert len(version.json()["mlflow_run_id"]) > 0


def test_successful_request(client):
    payload = {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5,
               "petal_length_cm": 1.4, "petal_width_cm": 0.2}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["species"] == "setosa"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert response.json()["model_version"]


@pytest.mark.parametrize("case_id", ["IRIS-019", "IRIS-020"])
def test_locked_invalid_cases(client, case_id):
    cases = [json.loads(s) for s in (ROOT / "eval/cases.jsonl").read_text(encoding="utf-8").splitlines() if s]
    case = next(c for c in cases if c["id"] == case_id)
    response = client.post("/predict", json=case["input"])
    assert response.status_code == 422
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "species" not in response.json()


@pytest.mark.parametrize("payload", [{}, {"sepal_length_cm": -10},
    {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5, "petal_length_cm": 1.4,
     "petal_width_cm": 0.2, "unexpected_field": "bad"}])
def test_reject_other_invalid_requests(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "species" not in response.json()
