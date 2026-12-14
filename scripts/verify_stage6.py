"""Check the released API and, optionally, saved monitoring reports.

  python scripts/verify_stage6.py
  python scripts/verify_stage6.py --full
"""
import argparse
import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.release_stage6 import verify as verify_registry  # noqa: E402


def verify_api():
    old = os.environ.get("IRIS_RELEASE_MODE")
    os.environ["IRIS_RELEASE_MODE"] = "production"
    try:
        from app.main import app
        with TestClient(app) as client:
            health = client.get("/health")
            info = client.get("/version")
            assert health.status_code == info.status_code == 200
            assert health.json()["release_status"] == "production"
            assert info.json()["release_status"] == "production"
            sample = {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5,
                      "petal_length_cm": 1.4, "petal_width_cm": 0.2}
            ok = client.post("/predict", json=sample)
            assert ok.status_code == 200 and ok.json()["species"] == "setosa"
            assert ok.json()["model_version"] == info.json()["model_version"]
            assert ok.json()["request_id"] == ok.headers["X-Request-ID"]
            bad = dict(sample, sepal_length_cm=-3.0)
            rejected = client.post("/predict", json=bad)
            assert rejected.status_code == 422 and "species" not in rejected.json()
        print("PASS: Stage-6 production FastAPI /health, /version, /predict and HTTP 422")
    finally:
        if old is None:
            os.environ.pop("IRIS_RELEASE_MODE", None)
        else:
            os.environ["IRIS_RELEASE_MODE"] = old


def verify_full():
    release = json.loads((ROOT / "reports/releases/production.json").read_text(encoding="utf-8"))
    for scenario, alert in (("normal", False), ("stress", True)):
        path = ROOT / f"reports/monitoring_stage6_{scenario}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["scenario"] == scenario
        assert report["model_version"] == release["registry_version"]
        assert report["release_status"] == "production"
        assert report["quality_alert"] is alert
        assert report["invalid_http_422"] == 2
        assert report["unhandled_http_errors"] == 0
        assert report["p95_latency_ms"] >= 0
    rollback = json.loads((ROOT / "reports/rollback_stage6.json").read_text(encoding="utf-8"))
    assert rollback["failed_deployment_detected"] is True
    assert rollback["stable_before"] is True
    assert rollback["stable_after"] is True
    assert rollback["registry_version_unchanged"] is True
    print("PASS: Stage-6 normal/stress monitoring and rollback evidence verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Require real HTTP monitoring and Docker rollback evidence")
    args = parser.parse_args()
    verify_registry()
    verify_api()
    if args.full:
        verify_full()
    print("PASS: stage 6 verified" + (" (full)" if args.full else " (release)"))


if __name__ == "__main__":
    main()
