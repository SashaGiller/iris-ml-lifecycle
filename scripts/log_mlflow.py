"""Record the trained models, metrics and source files in local MLflow.

Usage from the project root: python scripts/log_mlflow.py

Registration is not a production release; the API still needs to be checked.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from prepare_data import FEATURES, SPECIES
from verify_stage2 import main as verify_stage2

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "iris-ml-lifecycle"
REGISTRY_NAME = "iris-classifier"
TRACKING_URI = "sqlite:///mlflow.db"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def fingerprint(name, entry, validation, evaluation, manifest):
    """Create a stable key from the model, code and evaluation files."""
    inputs = {
        "name": name,
        "model_sha256": entry["model_sha256"],
        "data_version": manifest["data_version"],
        "eval_version": manifest["eval_version"],
        "train_sha256": manifest["sha256"]["data/train.csv"],
        "validation_sha256": manifest["sha256"]["data/validation.csv"],
        "eval_sha256": manifest["sha256"]["eval/valid_eval.csv"],
        "gate_sha256": manifest["sha256"]["eval/gate_v1.json"],
        "train_code_sha256": digest(ROOT / "scripts/train_models.py"),
        "evaluation_code_sha256": digest(ROOT / "scripts/evaluate_models.py"),
        "validation_metrics": entry["validation"],
        "eval_metrics": evaluation["metrics"][name],
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def matching_run(client, experiment_id, key):
    runs = client.search_runs(
        [experiment_id], filter_string=f"tags.stage3_fingerprint = '{key}'", max_results=100
    )
    finished = [run for run in runs if run.info.status == "FINISHED"]
    return finished[0] if finished else None


def log_one(name, entry, validation, evaluation, manifest, experiment_id, client):
    key = fingerprint(name, entry, validation, evaluation, manifest)
    existing = matching_run(client, experiment_id, key)
    if existing is not None:
        print(f"Reuse: {name}, run_id={existing.info.run_id}")
        return existing.info.run_id, key

    model = joblib.load(ROOT / entry["model_file"])  # Only locally created, verified model.
    example = pd.read_csv(ROOT / "data/train.csv")[FEATURES].head(2)
    signature = infer_signature(example, model.predict(example))
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({
            "stage": "3",
            "project": "iris-ml-lifecycle",
            "stage3_fingerprint": key,
            "git_commit": git_commit(),
            "data_version": manifest["data_version"],
            "eval_version": manifest["eval_version"],
            "gate_version": evaluation["gate_version"],
            "model_sha256": entry["model_sha256"],
            "train_sha256": manifest["sha256"]["data/train.csv"],
            "eval_sha256": manifest["sha256"]["eval/valid_eval.csv"],
            "preprocessing_version": "iris-4-features-v1",
            "experiment_role": "selected_candidate" if name == validation["selected_model"] else "baseline",
            "approval_status": "pending_api_check" if name == validation["selected_model"] else "rejected_by_metric",
        })
        mlflow.log_params({
            "model_name": name,
            "estimator": "DummyClassifier" if name == "dummy_v1" else "StandardScaler+LogisticRegression",
            "seed": validation["seed"],
            "training_examples": validation["train_size"],
            "validation_examples": validation["validation_size"],
            "eval_examples": 18,
            "num_features": len(FEATURES),
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
            "quality_threshold": json.loads((ROOT / "eval/gate_v1.json").read_text(encoding="utf-8"))["min_score"],
        })
        # Save the estimator parameters alongside its metrics.
        selected_params = (
            ["strategy", "random_state"] if name == "dummy_v1" else
            ["logisticregression__C", "logisticregression__max_iter",
             "logisticregression__random_state", "standardscaler__with_mean",
             "standardscaler__with_std"]
        )
        actual_params = model.get_params()
        for param in selected_params:
            if param in actual_params:
                mlflow.log_param(f"model_{param}", str(actual_params[param]))
        mlflow.log_metrics({
            "validation_macro_f1": entry["validation"]["macro_f1"],
            "validation_accuracy": entry["validation"]["accuracy"],
            "eval_macro_f1": evaluation["metrics"][name]["macro_f1"],
            "eval_accuracy": evaluation["metrics"][name]["accuracy"],
        })
        for path in [
            "data/manifest.json", "eval/gate_v1.json", "eval/cases.jsonl",
            "requirements-stage1.txt", "requirements-stage3.txt",
            "scripts/prepare_data.py", "scripts/train_models.py", "scripts/evaluate_models.py",
        ]:
            mlflow.log_artifact(str(ROOT / path), artifact_path="lineage")
        for path in [
            "reports/validation_metrics.json", "reports/validation_predictions.csv",
            "reports/eval_metrics.json", "reports/eval_predictions.csv",
            "reports/eval_errors.csv", "reports/error_analysis.md",
        ]:
            mlflow.log_artifact(str(ROOT / path), artifact_path="evaluation")
        info = mlflow.sklearn.log_model(
            sk_model=model, name="classifier", signature=signature, input_example=example
        )
        mlflow.set_tag("logged_model_uri", info.model_uri)
        print(f"Logged: {name}, run_id={run.info.run_id}")
        return run.info.run_id, key


def register_candidate(client, run_id, key, model_sha256):
    # Register the candidate first; production approval follows the API tests.
    versions = client.search_model_versions(f"name = '{REGISTRY_NAME}'")
    matching = [
        version for version in versions
        if version.tags.get("stage3_fingerprint") == key or version.run_id == run_id
    ]
    if matching:
        version = matching[0]
        print(f"Reuse registry version: {REGISTRY_NAME} v{version.version}")
        return version.version

    logged_uri = client.get_run(run_id).data.tags.get("logged_model_uri")
    if not logged_uri:
        raise RuntimeError(f"Logged model URI missing for run {run_id}")
    version = mlflow.register_model(model_uri=logged_uri, name=REGISTRY_NAME)
    client.set_model_version_tag(REGISTRY_NAME, version.version, "stage3_fingerprint", key)
    client.set_model_version_tag(REGISTRY_NAME, version.version, "model_sha256", model_sha256)
    client.set_model_version_tag(REGISTRY_NAME, version.version, "approval_status", "pending_api_check")
    print(f"Registered candidate only: {REGISTRY_NAME} v{version.version}")
    return version.version


def write_sample_request(model_file, version, run_id):
    """Try a local prediction before testing the HTTP service."""
    target = ROOT / "reports/mlflow_sample_request.json"
    if target.exists():
        saved = json.loads(target.read_text(encoding="utf-8"))
        if saved.get("mlflow_run_id") == run_id and saved.get("registry_version") == str(version):
            return
    model = joblib.load(ROOT / model_file)
    sample = pd.read_csv(ROOT / "data/train.csv")[FEATURES].head(1)
    start = time.perf_counter()
    prediction = model.predict(sample)
    duration = (time.perf_counter() - start) * 1000
    record = {
        "request_id": "stage3-local-inference-001",
        "kind": "local_inference_smoke_test_not_http",
        "mlflow_run_id": run_id,
        "registered_model": REGISTRY_NAME,
        "registry_version": str(version),
        "feature_count": len(FEATURES),
        "prediction": SPECIES[int(prediction[0])],
        "status": "ok",
        "latency_ms": round(duration, 3),
        "note": "An illustrative local model call; actual API requests and logs are stage 5.",
    }
    target.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    verify_stage2()
    # Keep MLflow metadata in the project directory.
    os.chdir(ROOT)
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()

    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((ROOT / "reports/validation_metrics.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "reports/eval_metrics.json").read_text(encoding="utf-8"))
    assert validation["selected_model"] == evaluation["selected_before_eval"]
    assert evaluation["overall_quality_gate"] == "PENDING_API_INVALID_INPUT_CHECK"
    assert evaluation["selected_metric_pass"] is True

    runs = {}
    fingerprints = {}
    for name, entry in validation["models"].items():
        run_id, key = log_one(name, entry, validation, evaluation, manifest, experiment.experiment_id, client)
        runs[name] = run_id
        fingerprints[name] = key

    selected = validation["selected_model"]
    version = register_candidate(
        client, runs[selected], fingerprints[selected], validation["models"][selected]["model_sha256"]
    )
    write_sample_request(validation["models"][selected]["model_file"], version, runs[selected])
    # Save a local prediction example with the selected run.
    with mlflow.start_run(run_id=runs[selected]):
        mlflow.log_artifact(str(ROOT / "reports/mlflow_sample_request.json"), artifact_path="inference")

    state = {
        "experiment": EXPERIMENT,
        "tracking_uri": TRACKING_URI,
        "data_version": manifest["data_version"],
        "eval_version": manifest["eval_version"],
        "selection_from_validation": selected,
        "eval_metric_gate_pass": True,
        "full_gate": "PENDING_API_INVALID_INPUT_CHECK",
        "runs": {name: {"run_id": runs[name], "input_fingerprint": fingerprints[name]}
                 for name in runs},
        "registry": {
            "name": REGISTRY_NAME,
            "version": str(version),
            "run_id": runs[selected],
            "approval_status": "pending_api_check",
            "production_alias_assigned": False,
        },
    }
    target = ROOT / "reports/mlflow_stage3.json"
    new_content = json.dumps(state, indent=2, ensure_ascii=False) + "\n"
    if not target.exists() or target.read_text(encoding="utf-8") != new_content:
        target.write_text(new_content, encoding="utf-8")
    print("\nPASS: stage 3 logging completed")
    print("Experiment:", EXPERIMENT, "ID:", experiment.experiment_id)
    print("Runs:", {name: run_id for name, run_id in runs.items()})
    print("Registry candidate:", REGISTRY_NAME, "version", version)
    print("Full release gate: PENDING_API_INVALID_INPUT_CHECK (API not yet implemented)")


if __name__ == "__main__":
    main()
