"""Approve the checked Iris model in the local MLflow Registry.

Usage from root:
  python scripts/release_stage6.py promote
  python scripts/release_stage6.py verify

No fitting, new model version, or Internet access. Never promote dummy_v1.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.stage4 import context, sha256, save_json  # noqa: E402

ALIAS = "production"
RELEASE_PATH = ROOT / "reports/releases/production.json"


def expected_manifest():
    state = context("logreg_v1")
    gate_file = ROOT / "reports/api_gate_stage5.json"
    if not gate_file.is_file():
        raise RuntimeError("Run Stage-5 API quality-gate verification first")
    stage5 = json.loads(gate_file.read_text(encoding="utf-8"))
    registry = state["stage3"]["registry"]
    model_sha = state["inputs"]["model_sha256"]
    conditions = {
        "api_quality_gate_passed": True,
        "production_released": False,  # This field describes the earlier API report.
        "valid_cases": 18,
        "invalid_cases": 2,
        "invalid_checks_passed": 2,
        "invalid_http_status": 422,
        "model": "logreg_v1",
        "registry_name": registry["name"],
        "registry_version": str(registry["version"]),
        "mlflow_run_id": registry["run_id"],
        "model_sha256": model_sha,
        "stage4_fingerprint": state["fingerprint"],
    }
    for key, value in conditions.items():
        if stage5.get(key) != value:
            raise RuntimeError(f"Stage-5 quality-gate report mismatch: {key}")
    if stage5.get("macro_f1", 0) < state["gate"]["min_score"]:
        raise RuntimeError("QUALITY_GATE_BLOCKED: API metric below threshold")
    if state["stage3"]["selection_from_validation"] != "logreg_v1":
        raise RuntimeError("Only the selected model can be released")

    return {
        "release_status": "production",
        "registry_alias": ALIAS,
        "registry_name": registry["name"],
        "registry_version": str(registry["version"]),
        "mlflow_run_id": registry["run_id"],
        "model_name": "logreg_v1",
        "model_sha256": model_sha,
        "stage4_fingerprint": state["fingerprint"],
        "api_gate_sha256": sha256(gate_file),
        "data_version": state["inputs"]["data_version"],
        "eval_version": state["inputs"]["eval_version"],
        "metric": "macro_f1",
        "macro_f1": stage5["macro_f1"],
        "quality_threshold": state["gate"]["min_score"],
        "valid_api_cases": 18,
        "invalid_api_cases": 2,
        "release_type": "model-registry-alias-and-pinned-container-snapshot",
        "note": "Promoted after Stage-5 API gate. Stage-3 metadata remains a historical snapshot.",
    }


def checked_client(manifest):
    os.chdir(ROOT)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    name = manifest["registry_name"]
    version = manifest["registry_version"]
    record = client.get_model_version(name, version)
    if record.run_id != manifest["mlflow_run_id"]:
        raise RuntimeError("Registry run_id does not match the Stage-3 selected run")
    if record.tags.get("model_sha256") != manifest["model_sha256"]:
        raise RuntimeError("Registry model checksum does not match the approved joblib")
    if record.tags.get("approval_status") != "pending_api_check":
        # Keep the original candidate status for audit purposes.
        raise RuntimeError("Unexpected historical Stage-3 approval tag")
    return client


def alias_version(client, name):
    try:
        return str(client.get_model_version_by_alias(name, ALIAS).version)
    except mlflow.exceptions.MlflowException as exc:
        # Ignore a missing alias, but surface other registry errors.
        if any(fragment in str(exc).lower() for fragment in (
                "not found", "does not exist", "resource_does_not_exist")):
            return None
        raise


def promote():
    manifest = expected_manifest()
    client = checked_client(manifest)
    name = manifest["registry_name"]
    version = manifest["registry_version"]
    previous = alias_version(client, name)
    if previous is not None and previous != version:
        raise RuntimeError(f"@{ALIAS} already points to v{previous}; refusing to replace it")
    client.set_registered_model_alias(name, ALIAS, version)
    client.set_model_version_tag(name, version, "stage6_release_status", "production")
    if alias_version(client, name) != version:
        raise RuntimeError("Registry production alias was not assigned correctly")
    RELEASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_json(RELEASE_PATH, manifest)
    print(f"PRODUCTION RELEASE PASS: {name} v{version} (@{ALIAS})")
    print(f"Run: {manifest['mlflow_run_id']}; Macro-F1 {manifest['macro_f1']:.4f}")
    print("Release snapshot:", RELEASE_PATH.relative_to(ROOT))
    print("No model training; the next step is Docker smoke-testing.")


def verify():
    expected = expected_manifest()
    if not RELEASE_PATH.is_file():
        raise RuntimeError("Production manifest not found: run promote first")
    actual = json.loads(RELEASE_PATH.read_text(encoding="utf-8"))
    if actual != expected:
        raise RuntimeError("Production manifest differs from checked Stage-5 lineage")
    client = checked_client(expected)
    if alias_version(client, expected["registry_name"]) != expected["registry_version"]:
        raise RuntimeError("Production alias differs from the release manifest")
    if client.get_model_version(expected["registry_name"], expected["registry_version"]).tags.get(
            "stage6_release_status") != "production":
        raise RuntimeError("Registry version is missing production release marker")
    print("PASS: Stage-6 Registry alias and pinned production manifest verified")
    print("Model:", expected["registry_name"], "v" + expected["registry_version"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["promote", "verify"])
    args = parser.parse_args()
    if args.command == "promote":
        promote()
    else:
        verify()


if __name__ == "__main__":
    main()
