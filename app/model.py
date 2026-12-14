"""Load the checked model and verify its saved metadata."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib

from pipeline.stage4 import context, load_json, sha256

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Candidate:
    estimator: object
    features: tuple[str, ...]
    class_names: tuple[str, ...]
    registry_name: str
    registry_version: str
    mlflow_run_id: str
    model_sha256: str


def load_candidate() -> Candidate:
    """Verify report and model checksums before loading joblib."""
    selected = os.getenv("IRIS_CANDIDATE", "logreg_v1")
    if selected != "logreg_v1":
        raise RuntimeError("Only the approved Stage-2 selection logreg_v1 may be served")

    state = context(selected)  # Validate the data, evaluation, threshold and model checksums.
    pointer_file = ROOT / "reports/pipeline/stage4_candidate.json"
    if not pointer_file.is_file():
        raise RuntimeError("Run Stage 4 for logreg_v1 before starting the API")
    pointer = json.loads(pointer_file.read_text(encoding="utf-8"))
    required = {
        "candidate": selected,
        "status": "candidate_ready_for_api_checks",
        "fingerprint": state["fingerprint"],
        "mlflow_run_id": state["inputs"]["mlflow_run_id"],
        "registry_name": state["stage3"]["registry"]["name"],
        "registry_version": state["stage3"]["registry"]["version"],
        "metric_gate_passed": True,
        "api_validation_pending": True,
        "production_released": False,
    }
    for key, expected in required.items():
        if pointer.get(key) != expected:
            raise RuntimeError(f"Stage-4 candidate is inconsistent: {key}")

    validation = load_json("reports/validation_metrics.json")
    entry = validation["models"][selected]
    model_path = ROOT / entry["model_file"]
    if sha256(model_path) != entry["model_sha256"]:
        raise RuntimeError("Candidate model file hash mismatch")
    model = joblib.load(model_path)  # Load only the model artifact created by this project.

    return Candidate(
        estimator=model,
        features=tuple(validation["features"]),
        class_names=tuple(validation["class_names"]),
        registry_name=pointer["registry_name"],
        registry_version=str(pointer["registry_version"]),
        mlflow_run_id=pointer["mlflow_run_id"],
        model_sha256=entry["model_sha256"],
    )


def load_active_model() -> Candidate:
    """Use candidate mode by default and check the release manifest in production.

    The SQLite MLflow database is consulted by the release script on the host.
    The container uses its verified, immutable snapshot; no MLflow server needed.
    """
    candidate = load_candidate()
    mode = os.getenv("IRIS_RELEASE_MODE", "candidate")
    if mode == "candidate":
        return candidate
    if mode != "production":
        raise RuntimeError(f"Unsupported IRIS_RELEASE_MODE: {mode}")

    release_file = ROOT / "reports/releases/production.json"
    if not release_file.is_file():
        raise RuntimeError("Missing approved Stage-6 production manifest")
    release = json.loads(release_file.read_text(encoding="utf-8"))
    gate_file = ROOT / "reports/api_gate_stage5.json"
    if not gate_file.is_file():
        raise RuntimeError("Missing Stage-5 API quality-gate report")
    api_gate = json.loads(gate_file.read_text(encoding="utf-8"))

    required_release = {
        "release_status": "production",
        "registry_alias": "production",
        "registry_name": candidate.registry_name,
        "registry_version": candidate.registry_version,
        "mlflow_run_id": candidate.mlflow_run_id,
        "model_sha256": candidate.model_sha256,
        "api_gate_sha256": sha256(gate_file),
    }
    for key, expected in required_release.items():
        if release.get(key) != expected:
            raise RuntimeError(f"Production manifest inconsistency: {key}")
    if not (api_gate.get("api_quality_gate_passed") is True
            and api_gate.get("invalid_checks_passed") == 2
            and api_gate.get("valid_cases") == 18
            and api_gate.get("mlflow_run_id") == candidate.mlflow_run_id
            and api_gate.get("registry_version") == candidate.registry_version
            and api_gate.get("model_sha256") == candidate.model_sha256):
        raise RuntimeError("Production rejected: Stage-5 API gate is inconsistent")
    return candidate
