"""Check model provenance and rejection of the baseline."""

import json
from pathlib import Path

from pipeline.stage4 import context

ROOT = Path(__file__).resolve().parents[1]


def test_good_candidate_passes_gate():
    state = context("logreg_v1")
    assert state["metrics"]["macro_f1"] >= state["gate"]["min_score"]
    pointer = json.loads((ROOT / "reports/pipeline/stage4_candidate.json").read_text(encoding="utf-8"))
    assert pointer["candidate"] == "logreg_v1"
    assert pointer["fingerprint"] == state["fingerprint"]
    assert pointer["production_released"] is False


def test_dummy_fails_gate():
    state = context("dummy_v1")
    assert state["metrics"]["macro_f1"] < state["gate"]["min_score"]
