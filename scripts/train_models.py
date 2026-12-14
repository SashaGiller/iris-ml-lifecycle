"""Stage 2: train two fixed Iris classifiers using train only; select by validation."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import FEATURES, SPECIES
from verify_stage1 import main as verify_stage1

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODELS = {
    "dummy_v1": DummyClassifier(strategy="most_frequent"),
    "logreg_v1": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y_true, y_pred):
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def main():
    verify_stage1()
    train = pd.read_csv(ROOT / "data/train.csv")
    validation = pd.read_csv(ROOT / "data/validation.csv")
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))

    records = {}
    prediction_tables = []
    for name, model in MODELS.items():
        model.fit(train[FEATURES], train["class_id"])
        predicted = model.predict(validation[FEATURES])
        path = ROOT / "models" / f"{name}.joblib"
        joblib.dump(model, path)
        records[name] = {
            "model_file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "model_sha256": sha256(path),
            "validation": scores(validation["class_id"], predicted),
        }
        table = validation[["source_index", *FEATURES]].copy()
        table.insert(0, "model", name)
        table["true_class"] = [SPECIES[k] for k in validation["class_id"]]
        table["predicted_class"] = [SPECIES[k] for k in predicted]
        table["correct"] = table["true_class"] == table["predicted_class"]
        prediction_tables.append(table)
        print(f"{name}: validation Macro-F1={records[name]['validation']['macro_f1']:.4f}, "
              f"Accuracy={records[name]['validation']['accuracy']:.4f}")

    # Selection is based exclusively on validation. The locked eval split is not read here.
    selected = max(MODELS, key=lambda name: (records[name]["validation"]["macro_f1"],
                                                records[name]["validation"]["accuracy"], name))
    report = {
        "stage": 2, "seed": SEED, "sklearn_version": sklearn.__version__,
        "train_size": len(train), "validation_size": len(validation),
        "features": FEATURES, "class_names": SPECIES,
        "data_version": manifest["data_version"],
        "train_sha256": manifest["sha256"]["data/train.csv"],
        "validation_sha256": manifest["sha256"]["data/validation.csv"],
        "selection_rule": "highest validation Macro-F1; then validation accuracy",
        "selected_model": selected, "models": records,
    }
    (ROOT / "reports/validation_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.concat(prediction_tables, ignore_index=True).to_csv(ROOT / "reports/validation_predictions.csv", index=False)
    print("Selected on validation:", selected)


if __name__ == "__main__":
    main()
