"""Airflow DAG for the Iris quality checks and candidate report.

Manual runs: conf {"candidate": "logreg_v1"} or {"candidate": "dummy_v1"}.
"""

import subprocess
import sys
from datetime import datetime, timezone

from airflow.sdk import dag, get_current_context, task

PROJECT_DIR = "/opt/airflow/iris_project"


def execute(step):
    conf = get_current_context()["dag_run"].conf or {}
    candidate = conf.get("candidate", "logreg_v1")
    if candidate not in {"dummy_v1", "logreg_v1"}:
        raise ValueError(f"Unknown candidate: {candidate!r}")
    process = subprocess.run(
        [sys.executable, "-m", "pipeline.stage4", step, "--candidate", candidate],
        cwd=PROJECT_DIR, text=True, capture_output=True,
    )
    print(process.stdout)
    if process.returncode:
        print(process.stderr)
        raise RuntimeError(f"{step} failed for {candidate}, exit={process.returncode}")
    return f"{step}: {candidate}"


@dag(dag_id="iris_quality_pipeline", schedule=None,
     start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
     catchup=False, max_active_runs=1,
     tags=["iris", "ml-lifecycle", "stage4"])
def iris_pipeline():
    @task
    def prepare():
        return execute("prepare")

    @task
    def evaluate():
        return execute("evaluate")

    @task
    def validate():
        return execute("validate")

    @task
    def publish():
        return execute("publish")

    prepare() >> evaluate() >> validate() >> publish()


iris_quality_pipeline = iris_pipeline()
