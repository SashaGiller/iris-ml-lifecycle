"""Check the saved project files without running training or Docker.

Usage from the repository root:
    python scripts/verify_stage7.py

Checks model versions, hashes, reports and documentation links.
Monitoring and rollback reports are checked as files, not re-executed.
"""

import hashlib
import json
import re
from urllib.parse import unquote
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    path = ROOT / relative
    if not path.is_file():
        raise AssertionError(f"Required file is missing: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(relative):
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main():
    required = [
        "README.md", "project_passport.md", "project_scope.md", "docs/EVIDENCE.md",
        "scripts/prepare_data.py", "scripts/train_models.py",
        "scripts/evaluate_models.py", "scripts/log_mlflow.py",
        "pipeline/stage4.py", "dags/iris_quality_pipeline.py",
        "app/main.py", "app/model.py", "Dockerfile",
        "docker-compose.airflow.yml", ".github/workflows/ci.yml",
        "reports/error_analysis.md", "reports/rollback_stage6.json",
        "reports/monitoring_stage6_normal.json",
        "reports/monitoring_stage6_stress.json",
    ]
    for path in required:
        assert (ROOT / path).is_file(), f"Missing project component: {path}"

    manifest = load("data/manifest.json")
    assert manifest["sizes"] == {
        "raw": 150, "train": 108, "validation": 24,
        "eval_valid": 18, "eval_cases": 20,
    }
    for path, checksum in manifest["sha256"].items():
        assert sha256(path) == checksum, f"Data checksum mismatch: {path}"

    gate = load("eval/gate_v1.json")
    assert gate["metric"] == "macro_f1" and gate["min_score"] == 0.8
    assert gate["invalid_input_expected_status"] == 422

    validation = load("reports/validation_metrics.json")
    evaluation = load("reports/eval_metrics.json")
    assert validation["selected_model"] == "logreg_v1"
    assert evaluation["selected_before_eval"] == "logreg_v1"
    assert evaluation["metrics"]["logreg_v1"]["macro_f1"] >= gate["min_score"]
    assert evaluation["metrics"]["dummy_v1"]["macro_f1"] < gate["min_score"]
    for item in ("dummy_v1", "logreg_v1"):
        info = validation["models"][item]
        assert sha256(info["model_file"]) == info["model_sha256"], item

    tracking = load("reports/mlflow_stage3.json")
    selected_run = tracking["runs"]["logreg_v1"]["run_id"]
    assert tracking["registry"]["run_id"] == selected_run
    assert tracking["registry"]["name"] == "iris-classifier"
    assert str(tracking["registry"]["version"]) == "1"

    candidate = load("reports/pipeline/stage4_candidate.json")
    api = load("reports/api_gate_stage5.json")
    production = load("reports/releases/production.json")
    assert candidate["candidate"] == api["model"] == "logreg_v1"
    assert candidate["mlflow_run_id"] == api["mlflow_run_id"] == selected_run
    assert production["mlflow_run_id"] == selected_run
    assert production["stage4_fingerprint"] == candidate["fingerprint"] == api["stage4_fingerprint"]
    assert production["registry_name"] == api["registry_name"] == tracking["registry"]["name"]
    assert str(production["registry_version"]) == str(api["registry_version"]) == "1"
    assert production["model_sha256"] == api["model_sha256"] == validation["models"]["logreg_v1"]["model_sha256"]
    assert production["api_gate_sha256"] == sha256("reports/api_gate_stage5.json")
    assert production["registry_alias"] == "production"
    assert production["release_status"] == "production"
    assert api["api_quality_gate_passed"] is True
    assert api["valid_cases"] == 18 and api["invalid_checks_passed"] == 2
    assert api["invalid_http_status"] == 422

    for scenario, expected_alert in (("normal", False), ("stress", True)):
        result = load(f"reports/monitoring_stage6_{scenario}.json")
        assert result["scenario"] == scenario
        assert result["quality_alert"] is expected_alert
        assert result["model_version"] == "1"
        assert result["invalid_http_422"] == 2
        assert result["unhandled_http_errors"] == 0
        assert result["representative_production_metrics"] is False
        assert result["p50_latency_ms"] >= 0 and result["p95_latency_ms"] >= 0

    rollback = load("reports/rollback_stage6.json")
    assert rollback["failed_deployment_detected"] is True
    assert rollback["stable_before"] is True and rollback["stable_after"] is True
    assert rollback["registry_version_unchanged"] is True
    assert rollback["rollback_kind"] == "docker_deployment_configuration_rollback_not_mlflow_model_rollback"

    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    # CI creates new MLflow Run IDs, so it must rebuild the release report before pytest.
    assert workflow.index("python scripts/verify_stage5.py") < workflow.index("python scripts/release_stage6.py promote")
    assert workflow.index("python scripts/release_stage6.py promote") < workflow.index("python -m pytest -q")

    # Check that both error cases are documented.
    analysis = (ROOT / "reports/error_analysis.md").read_text(encoding="utf-8")
    for case_id in ("IRIS-012", "IRIS-017"):
        assert f"## {case_id}" in analysis, f"Missing reviewed case: {case_id}"

    evidence_files = [
        "docs/evidence/03_mlflow/01_Базовая модель.jpg",
        "docs/evidence/03_mlflow/02_Логистическая регрессия.jpg",
        "docs/evidence/03_mlflow/03_Регистрация модели.jpg",
        "docs/evidence/03_mlflow/04_Выпуск модели.jpg",
        "docs/evidence/04_airflow/02_Конвейер в Airflow.jpg",
        "docs/evidence/04_airflow/04_Успешный запуск.jpg",
        "docs/evidence/04_airflow/05_Блокировка базовой модели.jpg",
        "docs/evidence/04_airflow/06_Повторный запуск.jpg",
        "docs/evidence/05_fastapi/04_Предсказание модели.jpg",
        "docs/evidence/05_fastapi/08_Проверка отрицательного значения.jpg",
        "docs/evidence/05_fastapi/11_Проверка отсутствующего поля.jpg",
        "docs/evidence/06_docker/04_Предсказание в Docker.png",
        "docs/evidence/06_docker/05_Журнал запросов Docker.png",
        "docs/evidence/08_monitoring/01_Успешный откат.jpg",
        "docs/evidence/08_monitoring/02_Итоговая проверка.jpg",
    ]
    for path in evidence_files:
        assert (ROOT / path).is_file(), f"Missing evidence screenshot: {path}"

    for document in ("README.md", "project_passport.md", "project_scope.md", "docs/EVIDENCE.md"):
        path = ROOT / document
        source = path.read_text(encoding="utf-8")
        for match in re.finditer(r"\]\((<[^>]+>|[^)\n]*)\)", source):
            target = match.group(1)
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (target.startswith("<") and target.endswith(">")):
                assert " " not in target, f"Unescaped space in Markdown link: {document}: {target}"
            relative = unquote(target.removeprefix("<").removesuffix(">"))
            assert (path.parent / relative).exists(), f"Broken Markdown link: {document}: {target}"

    print("PASS: stage 7 repository audit verified")
    print("Data, model hashes, MLflow lineage and release report are consistent")
    print("Saved monitoring and Docker rollback evidence checked (not re-executed)")
    print("CI rebuilds the release manifest before running production tests")
    print("This script does not check remote GitHub Actions or a live Docker container")


if __name__ == "__main__":
    main()
