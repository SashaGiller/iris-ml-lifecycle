"""Check saved models and metrics without retraining."""

import json
from pathlib import Path

import joblib
import pandas as pd

from prepare_data import FEATURES
from train_models import sha256, scores
from verify_stage1 import main as verify_stage1

ROOT = Path(__file__).resolve().parents[1]


def main():
    verify_stage1()
    val = json.loads((ROOT / "reports/validation_metrics.json").read_text(encoding="utf-8"))
    eva = json.loads((ROOT / "reports/eval_metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    gate = json.loads((ROOT / "eval/gate_v1.json").read_text(encoding="utf-8"))
    assert val["data_version"] == manifest["data_version"]
    assert val["features"] == FEATURES
    assert set(val["models"]) == {"dummy_v1", "logreg_v1"}
    assert val["selected_model"] == max(
        val["models"],
        key=lambda n: (val["models"][n]["validation"]["macro_f1"],
                       val["models"][n]["validation"]["accuracy"], n),
    )
    assert eva["selected_before_eval"] == val["selected_model"]
    assert eva["eval_sha256"] == manifest["sha256"]["eval/valid_eval.csv"]
    validation = pd.read_csv(ROOT / "data/validation.csv")
    evaluation = pd.read_csv(ROOT / "eval/valid_eval.csv")
    for name, entry in val["models"].items():
        model_path = ROOT / entry["model_file"]
        assert sha256(model_path) == entry["model_sha256"]
        model = joblib.load(model_path)
        for data, metric in [(validation, entry["validation"]), (evaluation, eva["metrics"][name])]:
            actual = scores(data["class_id"], model.predict(data[FEATURES]))
            assert actual == metric, f"Unexpected metrics for {name}"
    val_preds = pd.read_csv(ROOT / "reports/validation_predictions.csv")
    ev_preds = pd.read_csv(ROOT / "reports/eval_predictions.csv")
    assert len(val_preds) == 48 and len(ev_preds) == 36
    assert set(ev_preds["source_index"]) == set(evaluation["source_index"])
    assert len(pd.read_csv(ROOT / "reports/eval_errors.csv")) >= 2
    assert eva["selected_metric_pass"] == (eva["metrics"][val["selected_model"]]["macro_f1"] >= gate["min_score"])
    print("PASS: stage 2 verified")
    print("Two trained models saved; validation-only selection verified")
    print("Locked eval: 18 valid objects; selected model:", val["selected_model"])
    print("Stage 1 data and hashes unchanged")
    print("Quality gate status:", eva["overall_quality_gate"])


if __name__ == "__main__":
    main()
