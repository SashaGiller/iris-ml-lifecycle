"""Check saved Iris models and prepare a candidate for API testing.

Does not fit, tune, publish to production, or modify the MLflow registry.
Usage: python -m pipeline.stage4 run --candidate logreg_v1
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "reports" / "pipeline"
ALLOWED = {"dummy_v1", "logreg_v1"}
STEPS = ("prepare", "evaluate", "validate", "publish")
FEATURES = ("sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm")


def load_json(relpath):
    return json.loads((ROOT / relpath).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, content):
    """Write changed JSON files atomically; keep unchanged files untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == serialized:
        return path
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(serialized, encoding="utf-8")
    os.replace(temp, path)
    return path


def context(candidate):
    if candidate not in ALLOWED:
        raise ValueError(f"Unknown candidate: {candidate!r}; expected one of {sorted(ALLOWED)}")
    manifest = load_json("data/manifest.json")
    stage2 = load_json("reports/validation_metrics.json")
    eval_state = load_json("reports/eval_metrics.json")
    stage3 = load_json("reports/mlflow_stage3.json")
    gate = load_json("eval/gate_v1.json")
    entry = stage2["models"][candidate]
    model_path = ROOT / entry["model_file"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Stage-2 model not found: {model_path}")
    for rel, expected in manifest["sha256"].items():
        if sha256(ROOT / rel) != expected:
            raise RuntimeError(f"Stage-1 file changed: {rel}")
    if sha256(model_path) != entry["model_sha256"]:
        raise RuntimeError(f"Stage-2 model hash changed: {candidate}")
    if stage2["selected_model"] != "logreg_v1" or eval_state["selected_before_eval"] != "logreg_v1":
        raise RuntimeError("Selected model changed since stage 2")
    if stage3["selection_from_validation"] != "logreg_v1":
        raise RuntimeError("Stage-3 selection mismatch")
    if stage3["runs"].get(candidate, {}).get("run_id") is None:
        raise RuntimeError(f"Missing MLflow run ID for {candidate}")
    if stage3["registry"]["approval_status"] != "pending_api_check":
        raise RuntimeError("Unexpected Registry approval status")
    if stage3["registry"]["production_alias_assigned"]:
        raise RuntimeError("Stage-3 state says production alias was assigned")
    if gate["metric"] != "macro_f1" or gate["min_score"] != 0.8:
        raise RuntimeError("Unexpected quality gate configuration")
    if eval_state["overall_quality_gate"] != "PENDING_API_INVALID_INPUT_CHECK":
        raise RuntimeError("Full release gate status differs from stage 3")
    if stage2["features"] != list(FEATURES):
        raise RuntimeError("Feature set changed")

    inputs = {
        "candidate": candidate,
        "data_version": manifest["data_version"],
        "eval_version": manifest["eval_version"],
        "gate_version": gate["version"],
        "data_manifest_sha256": sha256(ROOT / "data/manifest.json"),
        "eval_sha256": manifest["sha256"]["eval/valid_eval.csv"],
        "gate_sha256": manifest["sha256"]["eval/gate_v1.json"],
        "model_sha256": entry["model_sha256"],
        "mlflow_run_id": stage3["runs"][candidate]["run_id"],
    }
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()
    run_dir = ARTIFACTS / f"{candidate}-{fingerprint[:12]}"
    return {"inputs": inputs, "fingerprint": fingerprint, "run_dir": run_dir,
            "model_path": model_path, "metrics": eval_state["metrics"][candidate],
            "gate": gate, "stage3": stage3}


def prepare(candidate):
    state = context(candidate)
    csv_path = ROOT / "eval/valid_eval.csv"
    data = pd.read_csv(csv_path)
    cases = [json.loads(line) for line in (ROOT / "eval/cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(data) != 18 or len(cases) != 20 or [c["id"] for c in cases] != [f"IRIS-{i+1:03}" for i in range(20)]:
        raise RuntimeError("Unexpected case count or ID sequence")
    if sum(c["category"] == "invalid" for c in cases) != 2:
        raise RuntimeError("Invalid-input cases must remain pending for API tests")
    for pos, case in enumerate(cases[:18]):
        if case["source_index"] != int(data.iloc[pos]["source_index"]):
            raise RuntimeError("Evaluation case alignment changed")
    document = {"step": "prepare", "status": "ok", "fingerprint": state["fingerprint"],
                "inputs": state["inputs"], "valid_eval_cases": len(data),
                "invalid_api_cases_pending": 2, "no_training": True}
    target = save_json(state["run_dir"] / "prepare.json", document)
    print(f"PREPARE PASS: {target}")
    return target


def evaluate(candidate):
    state = context(candidate)
    if not (state["run_dir"] / "prepare.json").exists():
        raise RuntimeError("Run prepare first")
    data = pd.read_csv(ROOT / "eval/valid_eval.csv")
    model = joblib.load(state["model_path"])  # Only locally trained, hash-verified model files.
    predicted = model.predict(data[list(FEATURES)])
    actual = data["class_id"]
    results = {
        "macro_f1": float(f1_score(actual, predicted, average="macro", labels=[0, 1, 2], zero_division=0)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1, 2]).tolist(),
    }
    recorded = state["metrics"]
    if abs(results["macro_f1"] - recorded["macro_f1"]) > 1e-10 or abs(results["accuracy"] - recorded["accuracy"]) > 1e-10 or results["confusion_matrix"] != recorded["confusion_matrix"]:
        raise RuntimeError("Newly computed metrics differ from saved stage-2 results")
    document = {"step": "evaluate", "status": "ok", "fingerprint": state["fingerprint"],
                "candidate": candidate, "scores": results, "source": "recomputed-from-locked-eval",
                "selected_in_stage2": candidate == "logreg_v1"}
    target = save_json(state["run_dir"] / "evaluate.json", document)
    print(f"EVALUATE PASS: Macro-F1 {results['macro_f1']:.4f}: {target}")
    return target


def validate(candidate):
    state = context(candidate)
    path = state["run_dir"] / "evaluate.json"
    if not path.exists():
        raise RuntimeError("Run evaluate first")
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    if evaluation["fingerprint"] != state["fingerprint"] or evaluation["candidate"] != candidate:
        raise RuntimeError("Stale or mismatched evaluation report")
    f1 = evaluation["scores"]["macro_f1"]
    passed = f1 >= state["gate"]["min_score"]
    target = save_json(state["run_dir"] / "validate.json", {
        "step": "validate", "status": "passed" if passed else "blocked",
        "candidate": candidate, "fingerprint": state["fingerprint"],
        "macro_f1": f1, "min_macro_f1": state["gate"]["min_score"],
        "metric_gate_passed": passed, "api_validation_pending": True,
        "production_release_permitted": False,
    })
    if not passed:
        print(f"QUALITY_GATE_BLOCKED: {candidate} Macro-F1 {f1:.4f} < {state['gate']['min_score']}")
        raise RuntimeError("QUALITY_GATE_BLOCKED: publish cannot run")
    print(f"VALIDATE PASS: {target} (API tests still pending)")
    return target


def publish(candidate):
    state = context(candidate)
    report = state["run_dir"] / "validate.json"
    if not report.exists():
        raise RuntimeError("Publish blocked: validation is missing")
    decision = load_external_json(report)
    if (decision["status"] != "passed" or decision["fingerprint"] != state["fingerprint"]
            or decision["candidate"] != candidate or not decision["metric_gate_passed"]):
        raise RuntimeError("Publish blocked: validation did not pass")
    if candidate != state["stage3"]["selection_from_validation"]:
        raise RuntimeError("Only the stage-2 selected candidate can be prepared for API")
    release = {"step": "publish", "status": "candidate_ready_for_api_checks",
               "candidate": candidate, "fingerprint": state["fingerprint"],
               "mlflow_run_id": state["inputs"]["mlflow_run_id"],
               "registry_name": state["stage3"]["registry"]["name"],
               "registry_version": state["stage3"]["registry"]["version"],
               "metric_gate_passed": True, "api_validation_pending": True,
               "production_released": False,
               "note": "Candidate handoff only; HTTP 422/production alias are deferred to Stage 5."}
    target = save_json(state["run_dir"] / "publish.json", release)
    pointer = save_json(ARTIFACTS / "stage4_candidate.json", release)
    print(f"PUBLISH CANDIDATE PASS: {target}; pointer: {pointer}")
    print("NOTE: No production release or MLflow alias was performed")
    return target


def load_external_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=(*STEPS, "run"))
    parser.add_argument("--candidate", choices=sorted(ALLOWED), default="logreg_v1")
    args = parser.parse_args()
    actions = {"prepare": prepare, "evaluate": evaluate,
               "validate": validate, "publish": publish}
    if args.step == "run":
        for step in STEPS:
            actions[step](args.candidate)
    else:
        actions[args.step](args.candidate)
    print(f"STAGE4_STEP_PASS: {args.step} {args.candidate}")


if __name__ == "__main__":
    main()
