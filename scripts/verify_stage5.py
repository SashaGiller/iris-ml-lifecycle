"""Check the FastAPI contract against the fixed evaluation cases."""

import json
import logging
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402
from pipeline.stage4 import context, save_json  # noqa: E402


def main():
    # Keep the test output short; the running API logs each request.
    logging.getLogger("iris_api").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    state = context("logreg_v1")
    cases = [json.loads(line) for line in (ROOT / "eval/cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(cases) == 20, "Expected exactly 20 Stage-1 evaluation cases"
    expected_classes, predicted_classes = [], []
    invalid_passed = 0

    with TestClient(app) as client:
        health = client.get("/health")
        version = client.get("/version")
        assert health.status_code == 200 and health.json()["status"] == "ok"
        assert version.status_code == 200
        assert version.json()["mlflow_run_id"] == state["inputs"]["mlflow_run_id"]
        assert version.json()["model_version"] == str(state["stage3"]["registry"]["version"])
        assert version.json()["release_status"] == "candidate_api_check"
        class_names = ["setosa", "versicolor", "virginica"]

        for case in cases:
            response = client.post("/predict", json=case["input"])
            assert response.headers.get("X-Request-ID"), case["id"]
            if case["category"] == "invalid":
                assert response.status_code == case["expected_result"]["http_status"], case["id"]
                assert "species" not in response.json(), "Invalid inputs must not be predicted"
                invalid_passed += 1
            else:
                assert response.status_code == 200, (case["id"], response.text)
                result = response.json()
                assert result["request_id"] == response.headers["X-Request-ID"]
                assert result["species"] in class_names
                expected_classes.append(class_names.index(case["expected_result"]["species"]))
                predicted_classes.append(class_names.index(result["species"]))

    assert len(expected_classes) == 18 and invalid_passed == 2
    macro_f1 = float(f1_score(expected_classes, predicted_classes, average="macro", labels=[0, 1, 2], zero_division=0))
    accuracy = float(accuracy_score(expected_classes, predicted_classes))
    saved_metrics = state["metrics"]
    assert abs(macro_f1 - saved_metrics["macro_f1"]) < 1e-10
    assert abs(accuracy - saved_metrics["accuracy"]) < 1e-10
    assert macro_f1 >= state["gate"]["min_score"], "QUALITY_GATE_BLOCKED"

    report = {
        "stage": 5,
        "model": "logreg_v1",
        "registry_name": state["stage3"]["registry"]["name"],
        "registry_version": str(state["stage3"]["registry"]["version"]),
        "mlflow_run_id": state["inputs"]["mlflow_run_id"],
        "stage4_fingerprint": state["fingerprint"],
        "model_sha256": state["inputs"]["model_sha256"],
        "valid_cases": 18,
        "invalid_cases": 2,
        "invalid_http_status": 422,
        "invalid_checks_passed": 2,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "metric_threshold": state["gate"]["min_score"],
        "api_quality_gate_passed": True,
        "production_released": False,
        "note": "API checks complete; production Registry alias/rollback deferred to Stage 6.",
    }
    path = save_json(ROOT / "reports/api_gate_stage5.json", report)
    print("PASS: stage 5 API verified")
    print(f"HTTP 200: 18 valid cases; HTTP 422: {invalid_passed} invalid cases")
    print(f"Macro-F1: {macro_f1:.4f}; threshold: {state['gate']['min_score']:.2f}")
    print("Registry model:", report["registry_name"], "v" + report["registry_version"])
    print("No production release or model retraining")
    print("Report:", path)


if __name__ == "__main__":
    main()
