"""Check production mode and release metadata."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import load_active_model

ROOT = Path(__file__).resolve().parents[1]


def test_stage6_does_not_allow_unknown_release_mode(monkeypatch):
    monkeypatch.setenv("IRIS_RELEASE_MODE", "totally-unknown")
    with pytest.raises(RuntimeError, match="Unsupported IRIS_RELEASE_MODE"):
        load_active_model()


def test_stage6_requires_manifest_in_production(monkeypatch, tmp_path):
    # Test a missing release report without changing files in the repository.
    from app import model as model_module
    monkeypatch.setenv("IRIS_RELEASE_MODE", "production")
    fake_root = tmp_path / "isolated"
    fake_root.mkdir()
    fake_candidate = model_module.Candidate(
        estimator=None, features=(), class_names=(), registry_name="iris-classifier",
        registry_version="1", mlflow_run_id="test", model_sha256="test",
    )
    monkeypatch.setattr(model_module, "load_candidate", lambda: fake_candidate)
    monkeypatch.setattr(model_module, "ROOT", fake_root)
    with pytest.raises(RuntimeError, match="Missing approved Stage-6 production manifest"):
        model_module.load_active_model()


def test_stage6_production_when_manifest_exists(monkeypatch):
    path = ROOT / "reports/releases/production.json"
    if not path.exists():
        pytest.skip("Stage-6 release has not been promoted yet")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["release_status"] == "production"
    monkeypatch.setenv("IRIS_RELEASE_MODE", "production")
    with TestClient(app) as client:
        info = client.get("/version")
        assert info.status_code == 200
        assert info.json()["release_status"] == "production"
        assert info.json()["model_version"] == manifest["registry_version"]
