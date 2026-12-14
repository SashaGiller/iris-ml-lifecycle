"""Measure API latency and prediction quality for two local scenarios.

Run against a localhost production service, no training or production drift claimed:
  python scripts/monitor_stage6.py --scenario normal
  python scripts/monitor_stage6.py --scenario stress
"""
import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["setosa", "versicolor", "virginica"]


def percentile(values, proportion):
    ordered = sorted(values)
    position = (len(ordered) - 1) * proportion
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def chosen_cases(scenario, cases):
    valid = [item for item in cases if item["category"] != "invalid"]
    invalid = [item for item in cases if item["category"] == "invalid"]
    if scenario == "normal":
        return valid + invalid
    # The stress sample repeats known mistakes. This is not real traffic drift.
    with (ROOT / "reports/eval_predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    wrong_ids = [r["case_id"] for r in rows
                 if r["model"] == "logreg_v1" and r["correct"].lower() == "false"]
    if len(wrong_ids) != 2:
        raise RuntimeError("Expected exactly two original evaluation mistakes")
    by_id = {item["id"]: item for item in valid}
    correct = [item for item in valid if item["id"] not in wrong_ids]
    return [by_id[wrong_ids[0]]] * 5 + [by_id[wrong_ids[1]]] * 5 + correct[:2] + invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["normal", "stress"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if not args.base_url.startswith("http://127.0.0.1:") and not args.base_url.startswith("http://localhost:"):
        raise RuntimeError("Monitoring demonstration must target localhost only")
    cases = [json.loads(line) for line in (ROOT / "eval/cases.jsonl").read_text(encoding="utf-8").splitlines() if line]
    chosen = chosen_cases(args.scenario, cases)
    durations = []
    expected = []
    predicted = []
    statuses = Counter()
    invalid_422 = 0
    unhandled = 0
    with httpx.Client(base_url=args.base_url, timeout=5) as client:
        health = client.get("/health").json()
        version = client.get("/version").json()
        if health.get("status") != "ok" or version.get("release_status") != "production":
            raise RuntimeError("Expected a healthy production-mode service")
        for case in chosen:
            started = time.perf_counter()
            response = client.post("/predict", json=case["input"])
            durations.append((time.perf_counter() - started) * 1000)
            statuses[str(response.status_code)] += 1
            if not response.headers.get("X-Request-ID"):
                raise RuntimeError("Missing X-Request-ID from the production API")
            if case["category"] == "invalid":
                if response.status_code == 422 and "species" not in response.json():
                    invalid_422 += 1
                else:
                    unhandled += 1
            elif response.status_code == 200:
                result = response.json()
                if result["model_version"] != version["model_version"]:
                    raise RuntimeError("Version changed while monitoring")
                expected.append(CLASSES.index(case["expected_result"]["species"]))
                predicted.append(CLASSES.index(result["species"]))
            else:
                unhandled += 1
    metric = float(f1_score(expected, predicted, labels=[0, 1, 2], average="macro", zero_division=0))
    threshold = json.loads((ROOT / "eval/gate_v1.json").read_text(encoding="utf-8"))["min_score"]
    is_alert = metric < threshold or invalid_422 != 2 or unhandled > 0
    if is_alert != (args.scenario == "stress"):
        raise RuntimeError(f"Unexpected monitoring status: {args.scenario}: alert={is_alert}")
    report = {
        "stage": 6,
        "scenario": args.scenario,
        "sample_type": ("fixed_18_eval_cases_plus_2_invalid" if args.scenario == "normal" else
                        "synthetic_traffic_mix_oversampling_two_real_model_errors"),
        "representative_production_metrics": False,
        "release_status": version["release_status"],
        "model_version": str(version["model_version"]),
        "requests": len(chosen),
        "valid_predictions": len(expected),
        "invalid_http_422": invalid_422,
        "unhandled_http_errors": unhandled,
        "http_status_counts": dict(statuses),
        "macro_f1": metric,
        "quality_threshold": threshold,
        "quality_alert": is_alert,
        "p50_latency_ms": round(statistics.median(durations), 3),
        "p95_latency_ms": round(percentile(durations, .95), 3),
        "monitoring_policy": "Investigate below threshold; do not auto-rollback on simulated sample skew",
    }
    target = ROOT / f"reports/monitoring_stage6_{args.scenario}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("PASS: production monitoring scenario", args.scenario)
    print(f"HTTP statuses: {dict(statuses)}; macro-F1={metric:.4f}; quality_alert={is_alert}")
    print(f"Latency p50={report['p50_latency_ms']} ms; p95={report['p95_latency_ms']} ms")
    print("Report:", target.relative_to(ROOT))
    if args.scenario == "stress":
        print("NOTE: Artificially oversampled hard cases. This is a stress simulation, not observed production drift.")


if __name__ == "__main__":
    main()
