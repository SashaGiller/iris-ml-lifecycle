"""Build the fixed Iris train, validation and evaluation splits.

No model training takes place here. Run from any working directory:
    python scripts/prepare_data.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
DATA_VERSION = "iris-split-v1"
EVAL_VERSION = "iris-eval-v1"
FEATURES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]
SPECIES = ["setosa", "versicolor", "virginica"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(frame, target):
    frame.to_csv(target, index=False, float_format="%.1f", lineterminator="\n")


def get_boundary_positions(train, evaluation):
    """Select four candidate ambiguous inputs using train class centroids only.

    This heuristic picks examples that look ambiguous. It does not prove
    that they lie on the true decision boundary.
    """
    train_x = train[FEATURES].to_numpy(dtype=float)
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale = np.where(scale == 0, 1, scale)
    centroids = np.stack([
        ((train.loc[train["class_id"] == klass, FEATURES].to_numpy(dtype=float) - center) / scale).mean(axis=0)
        for klass in range(3)
    ])
    eval_x = (evaluation[FEATURES].to_numpy(dtype=float) - center) / scale
    distances = np.linalg.norm(eval_x[:, None, :] - centroids[None, :, :], axis=2)
    two_smallest = np.sort(distances, axis=1)[:, :2]
    margin = two_smallest[:, 1] - two_smallest[:, 0]
    return set(np.argsort(margin, kind="stable")[:4].tolist())


def main():
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "eval").mkdir(exist_ok=True)
    iris = load_iris()
    frame = pd.DataFrame(iris.data, columns=FEATURES)
    frame.insert(0, "source_index", np.arange(len(frame)))
    frame["class_id"] = iris.target
    frame["species"] = [SPECIES[k] for k in iris.target]

    ids = frame.index.to_numpy()
    train_val_ids, eval_ids = train_test_split(
        ids, test_size=18, random_state=SEED, stratify=frame["class_id"]
    )
    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=24,
        random_state=SEED,
        stratify=frame.loc[train_val_ids, "class_id"],
    )
    paths = {
        "raw": ROOT / "data/iris_raw.csv",
        "train": ROOT / "data/train.csv",
        "validation": ROOT / "data/validation.csv",
        "eval_valid": ROOT / "eval/valid_eval.csv",
        "cases": ROOT / "eval/cases.jsonl",
        "gate": ROOT / "eval/gate_v1.json",
    }
    train = frame.loc[train_ids].sort_values("source_index").reset_index(drop=True)
    val = frame.loc[val_ids].sort_values("source_index").reset_index(drop=True)
    evaluation = frame.loc[eval_ids].sort_values("source_index").reset_index(drop=True)
    save_csv(frame, paths["raw"])
    save_csv(train, paths["train"])
    save_csv(val, paths["validation"])
    save_csv(evaluation, paths["eval_valid"])

    # Keep six held-out examples per species for the final evaluation.
    boundary = get_boundary_positions(train, evaluation)
    cases = []
    for i, row in evaluation.iterrows():
        cases.append({
            "id": f"IRIS-{i+1:03}",
            "category": "boundary" if i in boundary else "ordinary",
            "source_index": int(row["source_index"]),
            "input": {field: float(row[field]) for field in FEATURES},
            "expected_result": {"species": row["species"]},
        })
    # Invalid cases are tested separately through the API.
    cases.extend([
        {
            "id": "IRIS-019",
            "category": "invalid",
            "source_index": None,
            "input": {
                "sepal_length_cm": -2.0,
                "sepal_width_cm": 3.0,
                "petal_length_cm": 1.4,
                "petal_width_cm": 0.2,
            },
            "expected_result": {"http_status": 422},
        },
        {
            "id": "IRIS-020",
            "category": "invalid",
            "source_index": None,
            "input": {
                "sepal_length_cm": 5.1,
                "sepal_width_cm": 3.5,
                "petal_length_cm": 1.4,
                # Missing petal_width_cm
            },
            "expected_result": {"http_status": 422},
        },
    ])
    paths["cases"].write_text(
        "\n".join(json.dumps(case, ensure_ascii=False, sort_keys=True) for case in cases) + "\n",
        encoding="utf-8",
    )
    gate = {
        "version": "quality-gate-v1",
        "target": "valid-eval-cases-only",
        "metric": "macro_f1",
        "min_score": 0.80,
        "min_valid_cases": 18,
        "invalid_input_expected_status": 422,
        "invalid_input_cases": 2,
        "note": "An initial preset course threshold; fixed before final evaluation. Stage 1 does not evaluate a model.",
    }
    paths["gate"].write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "dataset": "Iris (scikit-learn built-in load_iris)",
        "data_version": DATA_VERSION,
        "eval_version": EVAL_VERSION,
        "split_seed": SEED,
        "algorithm": "two stratified train_test_split calls, then sorted by source_index",
        "sizes": {"raw": 150, "train": 108, "validation": 24, "eval_valid": 18, "eval_cases": 20},
        "features": FEATURES,
        "classes": SPECIES,
        "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): digest(path) for path in paths.values()},
        "note": "Do not use eval/valid_eval.csv or eval/cases.jsonl to train or tune models.",
    }
    (ROOT / "data/manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Stage 1 data generated")
    print("Train: 108 | Validation: 24 | Valid eval: 18 | All eval cases: 20")
    print("Data version:", DATA_VERSION, "| Eval version:", EVAL_VERSION)
    print("Eval SHA-256:", manifest["sha256"]["eval/cases.jsonl"])


if __name__ == "__main__":
    main()
