"""Evaluate saved models on the fixed Iris evaluation set."""

import json
import re
from pathlib import Path

import joblib
import pandas as pd

from prepare_data import FEATURES, SPECIES
from train_models import sha256, scores
from verify_stage1 import main as verify_stage1

ROOT = Path(__file__).resolve().parents[1]


def main():
    verify_stage1()
    val_report_path = ROOT / "reports/validation_metrics.json"
    if not val_report_path.exists():
        raise FileNotFoundError("First run: python scripts/train_models.py")
    val_report = json.loads(val_report_path.read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    for split in ["train", "validation"]:
        assert val_report[f"{split}_sha256"] == manifest["sha256"][f"data/{split}.csv"]
    evaluation = pd.read_csv(ROOT / "eval/valid_eval.csv")
    gate = json.loads((ROOT / "eval/gate_v1.json").read_text(encoding="utf-8"))

    all_predictions = []
    summary = {}
    for name, entry in val_report["models"].items():
        path = ROOT / entry["model_file"]
        assert sha256(path) == entry["model_sha256"], f"Model file changed: {name}"
        model = joblib.load(path)  # Only load locally created, trusted model files.
        predicted = model.predict(evaluation[FEATURES])
        summary[name] = scores(evaluation["class_id"], predicted)
        rows = evaluation[["source_index", *FEATURES]].copy()
        rows.insert(0, "model", name)
        rows.insert(1, "case_id", [f"IRIS-{i+1:03}" for i in range(len(evaluation))])
        rows["true_class"] = [SPECIES[k] for k in evaluation["class_id"]]
        rows["predicted_class"] = [SPECIES[k] for k in predicted]
        rows["correct"] = rows["true_class"] == rows["predicted_class"]
        all_predictions.append(rows)
        print(f"{name}: eval Macro-F1={summary[name]['macro_f1']:.4f}, "
              f"Accuracy={summary[name]['accuracy']:.4f}")

    selected = val_report["selected_model"]  # Never choose using eval scores.
    metric_pass = summary[selected]["macro_f1"] >= gate["min_score"]
    outcome = {
        "eval_version": manifest["eval_version"],
        "eval_sha256": manifest["sha256"]["eval/valid_eval.csv"],
        "gate_version": gate["version"],
        "selected_before_eval": selected,
        "selected_metric_pass": bool(metric_pass),
        "overall_quality_gate": "PENDING_API_INVALID_INPUT_CHECK" if metric_pass else "BLOCKED_BY_METRIC",
        "reason": "HTTP 422 tests on IRIS-019 and IRIS-020 are deferred to the FastAPI stage.",
        "metrics": summary,
    }
    (ROOT / "reports/eval_metrics.json").write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(ROOT / "reports/eval_predictions.csv", index=False)
    failures = predictions.loc[~predictions["correct"]]
    failures.to_csv(ROOT / "reports/eval_errors.csv", index=False)

    # Check that the saved analysis matches the model's actual mistakes.
    selected_failures = failures.loc[failures["model"] == selected]
    other_failures = failures.loc[failures["model"] != selected]
    examples = pd.concat([selected_failures, other_failures], ignore_index=True).head(2)
    analysis_path = ROOT / "reports/error_analysis.md"
    if not analysis_path.is_file():
        raise FileNotFoundError(
            "The reviewed error analysis is missing: reports/error_analysis.md"
        )
    existing = analysis_path.read_text(encoding="utf-8")
    recorded_ids = set(re.findall(r"^## (IRIS-\d{3})\b", existing, re.MULTILINE))
    current_ids = set(examples["case_id"])
    if recorded_ids != current_ids:
        raise RuntimeError(
            "The saved error analysis does not match the evaluation results: "
            "check reports/error_analysis.md"
        )
    print("Error analysis verified:", ", ".join(sorted(recorded_ids)))
    print("Selected model:", selected)
    print("Metric threshold:", gate["min_score"], "=>", "PASS" if metric_pass else "FAIL")
    print("Full quality gate is pending the two API input-validation checks.")
    print("Review errors in reports/error_analysis.md")


if __name__ == "__main__":
    main()
