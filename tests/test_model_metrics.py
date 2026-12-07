import hashlib
import json
import pytest
from fastapi.testclient import TestClient
from app import main


@pytest.fixture
def metrics_env(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "ROOT", tmp_path)
    directory = tmp_path / "models/metrics"
    directory.mkdir(parents=True)
    weights = tmp_path / "models/weights.pt"
    weights.write_bytes(b"trusted-test-fixture")
    monkeypatch.setattr(
        main, "model_settings", lambda: dict(weights=weights, imgsz=512)
    )
    monkeypatch.setattr(main, "pipeline_fingerprint", lambda: "current")
    monkeypatch.setattr(
        main,
        "load_detector",
        lambda *a: pytest.fail("Metrics must never load or run YOLO"),
    )
    report = dict(
        model=dict(sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), imgsz=512),
        pipeline_fingerprint="current",
    )
    return TestClient(main.app), directory / "latest.json", report


def test_metrics_missing_is_explicit(metrics_env):
    client, path, report = metrics_env
    assert client.get("/api/model/metrics").json()["available"] is False
    assert client.get("/api/model/metrics/report").status_code == 404


def test_saved_metrics_are_read_without_inference(metrics_env):
    client, path, report = metrics_env
    path.write_text(json.dumps(report))
    data = client.get("/api/model/metrics").json()
    assert data == dict(
        available=True,
        matches_active=True,
        report=report,
        is_latest=True,
        selected_id=None,
    )


@pytest.mark.parametrize("change", ["weights", "size", "pipeline"])
def test_stale_metrics_are_not_labelled_current(metrics_env, change):
    client, path, report = metrics_env
    if change == "weights":
        report["model"]["sha256"] = "old"
    elif change == "size":
        report["model"]["imgsz"] = 640
    else:
        report["pipeline_fingerprint"] = "old"
    path.write_text(json.dumps(report))
    data = client.get("/api/model/metrics").json()
    assert data["available"] is True and data["matches_active"] is False


def test_corrupted_metrics_return_readable_error(metrics_env):
    client, path, report = metrics_env
    path.write_text("invalid json")
    assert client.get("/api/model/metrics").status_code == 503


def test_saved_metrics_download(metrics_env):
    client, path, report = metrics_env
    path.write_text(json.dumps(report))
    response = client.get("/api/model/metrics/report")
    assert response.status_code == 200 and response.json() == report
    assert "attachment" in response.headers["content-disposition"]


def test_unknown_or_traversal_history_id_is_rejected(metrics_env):
    client, path, report = metrics_env
    assert (
        client.get("/api/model/metrics", params={"evaluation": "../secret"}).status_code
        == 404
    )
    assert (
        client.get(
            "/api/model/metrics/report", params={"evaluation": "eval_0000000000000000"}
        ).status_code
        == 404
    )


def test_history_selection_and_download_do_not_change_active_model(metrics_env):
    from app.metrics_history import archive_evaluation

    client, path, report = metrics_env
    report["model"]["version"] = "v1"
    report.update(
        evaluated_at="2026-11-24T10:00:00+00:00",
        images=dict(
            image_count=25,
            precision=0.9,
            recall=0.8,
            f1=0.85,
            map50=None,
            map50_95=None,
        ),
    )
    ident = archive_evaluation(report, root=path.parents[2])
    response = client.get("/api/model/metrics", params={"evaluation": ident})
    assert response.status_code == 200
    assert (
        response.json()["selected_id"] == ident
        and response.json()["is_latest"] is False
    )
    assert (
        client.get("/api/model/metrics/report", params={"evaluation": ident}).json()[
            "evaluation_id"
        ]
        == ident
    )
    assert (
        client.get("/api/model/metrics/history").json()["evaluations"][0]["id"] == ident
    )


def test_publishing_retains_previous_evaluations(metrics_env):
    from app.metrics_history import archive_evaluation, read_index

    client, path, report = metrics_env
    report["model"]["version"] = "v1"
    report.update(
        evaluated_at="2026-11-24T10:00:00+00:00",
        images=dict(
            image_count=25,
            precision=0.9,
            recall=0.8,
            f1=0.85,
            map50=None,
            map50_95=None,
        ),
    )
    root = path.parents[2]
    first = archive_evaluation(report, root=root, publish=True)
    report["evaluated_at"] = "2026-11-25T10:00:00+00:00"
    second = archive_evaluation(report, root=root, publish=True)
    assert first != second and len(read_index(root)["evaluations"]) == 2
    assert client.get("/api/model/metrics").json()["selected_id"] == second
    assert (
        client.get("/api/model/metrics", params={"evaluation": first}).json()[
            "is_latest"
        ]
        is False
    )


def test_archiving_same_published_report_is_idempotent(metrics_env):
    from app.metrics_history import archive_evaluation, read_index

    client, path, report = metrics_env
    report["model"]["version"] = "v1"
    report.update(
        evaluated_at="2026-11-24T10:00:00+00:00",
        images=dict(
            image_count=25,
            precision=0.9,
            recall=0.8,
            f1=0.85,
            map50=None,
            map50_95=None,
        ),
    )
    root = path.parents[2]
    first = archive_evaluation(report, root=root, publish=True)
    second = archive_evaluation(json.loads(path.read_text(encoding="utf-8")), root=root, publish=True)
    assert first == second and len(read_index(root)["evaluations"]) == 1
