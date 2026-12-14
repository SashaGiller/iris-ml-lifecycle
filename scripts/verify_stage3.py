"""Check saved MLflow runs and the candidate registry entry."""

import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from prepare_data import FEATURES
from verify_stage2 import main as verify_stage2

ROOT = Path(__file__).resolve().parents[1]


def main():
    verify_stage2()
    os.chdir(ROOT)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    client = MlflowClient()
    state = json.loads((ROOT / "reports/mlflow_stage3.json").read_text(encoding="utf-8"))
    validation = json.loads((ROOT / "reports/validation_metrics.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "reports/eval_metrics.json").read_text(encoding="utf-8"))

    experiment = client.get_experiment_by_name(state["experiment"])
    assert experiment is not None, "Missing MLflow experiment"
    assert set(state["runs"]) == {"dummy_v1", "logreg_v1"}
    for name, info in state["runs"].items():
        run = client.get_run(info["run_id"])
        assert run.info.experiment_id == experiment.experiment_id
        assert run.info.status == "FINISHED"
        assert run.data.tags["stage3_fingerprint"] == info["input_fingerprint"]
        assert run.data.tags["model_sha256"] == validation["models"][name]["model_sha256"]
        assert abs(run.data.metrics["validation_macro_f1"] - validation["models"][name]["validation"]["macro_f1"]) < 1e-10
        assert abs(run.data.metrics["eval_macro_f1"] - evaluation["metrics"][name]["macro_f1"]) < 1e-10
        assert run.data.tags.get("logged_model_uri"), f"No MLflow model artifact for {name}"
        for section in ["lineage", "evaluation"]:
            assert client.list_artifacts(info["run_id"], section), f"No {section} artifacts for {name}"
        matches = client.search_runs([experiment.experiment_id],
                                     filter_string=f"tags.stage3_fingerprint = '{info['input_fingerprint']}'")
        assert len([r for r in matches if r.info.status == "FINISHED"]) == 1, f"Duplicate {name} runs"

    selected = validation["selected_model"]
    registry = state["registry"]
    assert selected == "logreg_v1" and registry["run_id"] == state["runs"][selected]["run_id"]
    version = client.get_model_version(registry["name"], registry["version"])
    assert version.tags["approval_status"] == "pending_api_check"
    assert version.tags["model_sha256"] == validation["models"][selected]["model_sha256"]
    assert not registry["production_alias_assigned"]
    model_uri = f"models:/{registry['name']}/{registry['version']}"
    loaded = mlflow.sklearn.load_model(model_uri)
    original = joblib.load(ROOT / validation["models"][selected]["model_file"])
    samples = pd.read_csv(ROOT / "data/validation.csv")[FEATURES].head(4)
    assert (loaded.predict(samples) == original.predict(samples)).all(), "Registry model differs from saved model"
    local_request = json.loads((ROOT / "reports/mlflow_sample_request.json").read_text(encoding="utf-8"))
    assert local_request["kind"] == "local_inference_smoke_test_not_http"
    assert local_request["mlflow_run_id"] == registry["run_id"]
    assert state["full_gate"] == "PENDING_API_INVALID_INPUT_CHECK"

    print("PASS: stage 3 verified")
    print("Two MLflow runs have expected metrics and lineage artifacts")
    print(f"Registered candidate: {registry['name']} v{registry['version']}")
    print("Registry model predicts identically to the saved stage-2 model")
    print("No production release performed: API invalid-input checks remain pending")


if __name__ == "__main__":
    main()
