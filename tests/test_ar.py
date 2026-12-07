import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.counting import Detection
from app.main import app, sessions
from app.processing import Session
from test_verification import order


def test_ar_frame_projects_only_confirmed_visible_boxes(tmp_path, monkeypatch):
    sku = "SKU-001"
    first = Detection(1, sku, 0.99, (0.25, 0.30, 0.40, 0.50))
    second = Detection(2, sku, 0.99, (0.55, 0.30, 0.70, 0.50))
    wrong = Detection(3, "SKU-003", 0.99, (0.75, 0.30, 0.90, 0.50))
    duplicate = Detection(4, sku, 0.98, second.box)
    outside = Detection(1, sku, 0.99, (0.0, 0.30, 0.08, 0.50))
    disputed = Detection(2, "SKU-002", 0.99, second.box)
    roi = [(0.15, 0.15), (0.95, 0.15), (0.95, 0.85), (0.15, 0.85)]
    item = order().items[0].model_dump() | {"quantity": 1}
    session = Session(
        "ar-test", order([item]), "real", roi,
        {"confirm_frames": 2, "confirm_seconds": 0.05, "exit_frames": 2, "exit_seconds": 0.05},
        False, output_directory=tmp_path / "session",
    )
    monkeypatch.setitem(sessions, session.id, session)
    client = TestClient(app)
    url = f"/api/sessions/{session.id}/ar"

    def update(detections):
        session.frame_number += 1
        session.video_time = session.frame_number / 10
        for event in session.counter.update(detections, session.video_time):
            session.verifier.apply(event)
        # Each frame gets a different background to catch stale image/metadata pairs.
        level = session.frame_number * 20
        image = np.full((120, 160, 3), level, np.uint8)
        session.annotate(image, detections)
        response = client.get(url, params={"after": session.frame_number - 1})
        frame = response.json()["frame"]
        assert response.headers["Cache-Control"] == "no-store"
        assert frame["number"] == session.frame_number
        assert frame["time"] == session.video_time
        jpeg = np.frombuffer(base64.b64decode(frame["jpeg"]), np.uint8)
        assert abs(int(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[0, 0, 0]) - level) <= 2
        assert client.get(url, params={"after": frame["number"]}).json()["frame"] is None
        return {marker["box_id"]: (marker["status"], marker["box"]) for marker in frame["markers"]}

    assert update([first, second, wrong, duplicate]) == {}
    confirmed = update([first, second, wrong, duplicate])
    assert confirmed == {
        1: ("correct", list(first.box)),
        2: ("excess", list(second.box)),
        3: ("unexpected", list(wrong.box)),
    }
    hidden = update([second, wrong])
    assert hidden == {2: confirmed[2], 3: confirmed[3]}
    assert session.verifier.snapshot()["inventory"][sku] == 2

    assert update([outside, second, wrong]) == hidden
    assert update([outside, second, wrong]) == {2: ("correct", list(second.box)), 3: confirmed[3]}
    assert session.verifier.snapshot()["inventory"][sku] == 1
    assert update([disputed, wrong]) == {3: confirmed[3]}
    assert session.verifier.snapshot()["inventory"][sku] == 1


def test_ar_keeps_explicit_simulation_without_markers(tmp_path):
    session = Session(
        "sim", order(), "simulation", [(0, 0), (1, 0), (1, 1)],
        {}, False, output_directory=tmp_path / "session",
    )
    session.frame_number = 2
    session.demo_event(2)
    session.annotate(np.zeros((120, 480, 3), np.uint8), [])
    packet = session.ar_snapshot(0)
    assert packet["mode"] == "simulation"
    assert packet["frame"]["markers"] == []


