"""Demonstrate recovery from a rejected Docker configuration.

Sequence: stable production -> faulty *configuration* -> previous stable configuration.
This is a deliberate configuration failure, not a new model or real outage.

Requires: docker build -t iris-ml-lifecycle:stage6-stable .
          docker daemon, port 8000 free, no conflicting iris-stage6-demo container.
"""

import json
import subprocess
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "iris-ml-lifecycle:stage6-stable"
NAME = "iris-stage6-demo"
BASE = "http://127.0.0.1:8000"
SAMPLE = {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5,
          "petal_length_cm": 1.4, "petal_width_cm": 0.2}


def docker(*args, check=True):
    return subprocess.run(["docker", *args], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", check=check)


def ensure_free():
    present = docker("container", "inspect", NAME, check=False)
    if present.returncode == 0:
        raise RuntimeError(f"Docker container {NAME} already exists. Remove it manually if appropriate.")
    built = docker("image", "inspect", IMAGE, check=False)
    if built.returncode != 0:
        raise RuntimeError("Build the stable image first: docker build -t iris-ml-lifecycle:stage6-stable .")


def start(selected):
    result = docker("run", "--detach", "--name", NAME,
                    "--publish", "127.0.0.1:8000:8000",
                    "--env", "IRIS_RELEASE_MODE=production",
                    "--env", f"IRIS_CANDIDATE={selected}", IMAGE)
    return result.stdout.strip()


def remove():
    docker("rm", "-f", NAME, check=False)


def wait_for_healthy(seconds=25):
    with httpx.Client(timeout=1.5) as client:
        for _ in range(seconds * 2):
            try:
                health = client.get(BASE + "/health")
                version = client.get(BASE + "/version")
                if (health.status_code == 200 and health.json().get("status") == "ok"
                        and version.json().get("release_status") == "production"):
                    prediction = client.post(BASE + "/predict", json=SAMPLE)
                    if prediction.status_code == 200 and prediction.json().get("species") == "setosa":
                        return version.json()
            except (httpx.RequestError, ValueError):
                pass
            time.sleep(.5)
    raise RuntimeError(f"No healthy production service at {BASE} within {seconds}s")


def wait_for_bad_shutdown(seconds=18):
    for _ in range(seconds * 2):
        inspected = docker("inspect", "--format", "{{.State.Status}}", NAME, check=False)
        status = inspected.stdout.strip()
        if status in {"exited", "dead"}:
            logs = docker("logs", NAME, check=False).stderr
            if not ("Only the approved Stage-2 selection" in logs or
                    "Only the approved Stage-2 selection" in docker("logs", NAME, check=False).stdout):
                raise RuntimeError("Faulty container failed, but not for the intended configuration error")
            return logs[-1200:]
        time.sleep(.5)
    raise RuntimeError("Faulty configuration did not stop the container as expected")


def main():
    ensure_free()
    before = after = None
    failed = False
    try:
        print("1/3 Starting last known-good production deployment...")
        start("logreg_v1")
        before = wait_for_healthy()
        print("PASS: stable /health, /version and /predict")
        remove()

        print("2/3 Simulating a bad *deployment configuration* (NOT a new model)...")
        start("dummy_v1")
        diagnostic = wait_for_bad_shutdown()
        failed = True
        print("PASS: candidate selection was rejected; bad container never became healthy")
        remove()

        print("3/3 Rolling back to the previous working deployment configuration...")
        start("logreg_v1")
        after = wait_for_healthy()
        if before["model_version"] != after["model_version"]:
            raise RuntimeError("Model registry version changed unexpectedly during rollback")
        print("PASS: restored /health, /version and /predict")
        report = {
            "stage": 6,
            "scenario": "local_docker_bad_configuration_and_recovery",
            "not_a_model_retraining": True,
            "not_a_real_incident": True,
            "image_tag": IMAGE,
            "model_version": str(before["model_version"]),
            "stable_before": True,
            "failed_deployment_detected": failed,
            "fault": "IRIS_CANDIDATE=dummy_v1 rejected at startup; quality-gate bypass prevented",
            "fault_log_excerpt": diagnostic,
            "rollback_action": "recreate previous image with IRIS_CANDIDATE=logreg_v1",
            "stable_after": True,
            "registry_version_unchanged": True,
            "rollback_kind": "docker_deployment_configuration_rollback_not_mlflow_model_rollback",
        }
        path = ROOT / "reports/rollback_stage6.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("PASS: stage 6 Docker rollback demonstrated")
        print("Report:", path.relative_to(ROOT))
    finally:
        remove()


if __name__ == "__main__":
    main()
