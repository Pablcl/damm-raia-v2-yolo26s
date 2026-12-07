import json
import time
import cv2
import numpy as np
from app import processing
from app.processing import Session, video_info
from test_verification import order


def wait_until(predicate, timeout=8):
    limit = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > limit:
            raise AssertionError("Tiempo agotado esperando al worker")
        time.sleep(0.02)


def test_simulation_pause_resume_stop_and_export(tmp_path, monkeypatch):
    monkeypatch.setattr(processing, "ROOT", tmp_path)
    session = Session(
        "test", order(), "simulation", [(0, 0), (1, 0), (1, 1), (0, 1)], {}, False, check_sequence=True
    )
    session.worker.start()
    wait_until(lambda: session.frame_number >= 2)
    session.control("pause")
    wait_until(lambda: session.status == "paused")
    count = session.frame_number
    time.sleep(0.15)
    assert session.frame_number == count
    session.control("confirm")
    assert session.verifier.current == 1
    session.control("resume")
    wait_until(lambda: session.frame_number > count)
    session.control("stop")
    session.worker.join(5)
    assert not session.worker.is_alive()
    assert session.status == "stopped" and not session.verifier.finalized
    session.control("finish")
    report = json.loads((session.directory / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "simulation" and report["finalized"]
    assert "frame" not in report
    capture = cv2.VideoCapture(str(session.directory / "annotated.avi"))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == count + 1
    capture.release()


def test_real_pipeline_with_controlled_detector_not_model_accuracy(
    tmp_path, monkeypatch
):
    """Real video IO + event pipeline, injected test detections, no claim about YOLO."""
    from app.counting import Detection

    monkeypatch.setattr(processing, "ROOT", tmp_path)
    path = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for _ in range(15):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()
    meta = video_info(path)

    class ControlledDetector:
        def process(self, frame):
            return [Detection(1, "SKU-001", 0.99, (0.4, 0.4, 0.6, 0.6))]

    monkeypatch.setattr(processing, "Detector", ControlledDetector)
    session = Session(
        "controlled",
        order(),
        "real",
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        {},
        False,
        path,
        meta,
    )
    session.worker.start()
    session.worker.join(8)
    assert session.status == "completed", session.error
    snapshot = session.snapshot()
    assert snapshot["total_detected"] == 1 and snapshot["placed"] == 1
    assert snapshot["video_progress"] == 1 and snapshot["result"] == "Incorrecto"


def test_real_order_with_matching_count_waits_for_review_if_box_disappears(tmp_path):
    from app.counting import Detection

    item = order().items[0].model_dump() | {"quantity": 1}
    session = Session(
        "review", order([item]), "real", [(0, 0), (1, 0), (1, 1), (0, 1)],
        {}, False, output_directory=tmp_path / "review",
    )
    detection = Detection(1, "SKU-001", .95, (.4, .4, .6, .6))
    for frame in range(8):
        for event in session.counter.update([detection], frame / 10):
            session.verifier.apply(event)
    session.counter.update([], .8)
    session.video_time = .8
    session.status = "stopped"
    session.control("finish")
    assert session.snapshot()["inventory"] == {"SKU-001": 1}
    assert session.snapshot()["result"] == "Pendiente de revisión"
    alert = next(a for a in session.verifier.alerts if a["kind"] == "uncertain")
    session.control("review", alert["id"])
    session.control("finish")
    assert session.snapshot()["result"] == "Correcto"


def test_bad_video_fails(tmp_path):
    import pytest

    path = tmp_path / "bad.avi"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        video_info(path)
