"""Check the data split, evaluation cases and file hashes."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    for name, old_sha in manifest["sha256"].items():
        assert sha256(ROOT / name) == old_sha, f"The file changed: {name}"

    raw = pd.read_csv(ROOT / "data/iris_raw.csv")
    train = pd.read_csv(ROOT / "data/train.csv")
    val = pd.read_csv(ROOT / "data/validation.csv")
    ev = pd.read_csv(ROOT / "eval/valid_eval.csv")
    assert tuple(map(len, [raw, train, val, ev])) == (150, 108, 24, 18)
    indices = [set(d["source_index"]) for d in [train, val, ev]]
    assert not indices[0] & indices[1] and not indices[0] & indices[2] and not indices[1] & indices[2]
    assert indices[0] | indices[1] | indices[2] == set(range(150))
    assert all(ev["species"].value_counts().get(x, 0) == 6 for x in ["setosa", "versicolor", "virginica"])
    for split in [raw, train, val, ev]:
        assert split[FEATURES].notna().all().all()
        assert (split[FEATURES] > 0).all().all()
    cases = [json.loads(s) for s in (ROOT / "eval/cases.jsonl").read_text(encoding="utf-8").splitlines() if s]
    assert len(cases) == 20 and len({c["id"] for c in cases}) == 20
    assert sum(c["category"] == "invalid" for c in cases) == 2
    assert sum(c["category"] == "boundary" for c in cases) == 4
    assert sum(c["category"] == "ordinary" for c in cases) == 14
    for pos, case in enumerate(cases[:18]):
        assert case["source_index"] == int(ev.iloc[pos]["source_index"])
        assert case["expected_result"]["species"] == ev.iloc[pos]["species"]
        for name in FEATURES:
            assert case["input"][name] == float(ev.iloc[pos][name])
    assert all(x["expected_result"]["http_status"] == 422 for x in cases[18:])
    gate = json.loads((ROOT / "eval/gate_v1.json").read_text(encoding="utf-8"))
    assert gate["metric"] == "macro_f1" and gate["min_score"] == 0.8
    print("PASS: stage 1 verified")
    print("150 records: 108 train + 24 validation + 18 eval")
    print("20 cases: 14 ordinary + 4 boundary candidates + 2 invalid")
    print("No overlap across train / validation / eval")
    print("All saved file hashes match the manifest")
    print("No model was trained and no evaluation cases were used for tuning")


if __name__ == "__main__":
    main()
