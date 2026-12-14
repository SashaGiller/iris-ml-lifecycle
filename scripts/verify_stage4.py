"""Check accepted, rejected and repeated pipeline runs."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def execute(candidate):
    return subprocess.run([sys.executable, "-m", "pipeline.stage4", "run", "--candidate", candidate],
                          cwd=ROOT, capture_output=True, text=True)


def folder_hashes():
    folder = ROOT / "reports/pipeline"
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*.json"))}


def main():
    good = execute("logreg_v1")
    assert good.returncode == 0, good.stdout + "\n" + good.stderr
    pointer = json.loads((ROOT / "reports/pipeline/stage4_candidate.json").read_text(encoding="utf-8"))
    assert pointer["candidate"] == "logreg_v1"
    assert pointer["status"] == "candidate_ready_for_api_checks"
    assert pointer["api_validation_pending"] is True
    assert pointer["production_released"] is False
    state = folder_hashes()

    bad = execute("dummy_v1")
    assert bad.returncode != 0 and "QUALITY_GATE_BLOCKED" in bad.stdout, bad.stdout + "\n" + bad.stderr
    assert state["stage4_candidate.json"] == folder_hashes()["stage4_candidate.json"]
    blocked = list((ROOT / "reports/pipeline").glob("dummy_v1-*/validate.json"))
    assert blocked and all(json.loads(p.read_text(encoding="utf-8"))["status"] == "blocked" for p in blocked)
    assert not list((ROOT / "reports/pipeline").glob("dummy_v1-*/publish.json"))

    with_bad = folder_hashes()
    repeated = execute("logreg_v1")
    assert repeated.returncode == 0, repeated.stdout + "\n" + repeated.stderr
    assert folder_hashes() == with_bad, "Repeated run changed artifacts"
    print("PASS: stage 4 pipeline verified locally")
    print("logreg_v1: candidate prepared, NOT production release")
    print("dummy_v1: quality gate blocked publish")
    print("repeat: identical JSON artifacts; no new model training")
    print("Airflow UI execution must be verified separately")


if __name__ == "__main__":
    main()
