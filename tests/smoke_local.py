"""Run against an idle local server started with start.bat; explicit simulation QA."""

import io
import json
import time
from pathlib import Path
import cv2
import httpx
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/qa"
    output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=30) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/health").json()["status"] == "ok"
        model = client.get("/api/model").json()
        order = client.get("/api/example").json()
        parsed = client.post(
            "/api/orders", files={"file": ("order.json", json.dumps(order))}
        )
        assert parsed.status_code == 200
        source = output / "input.avi"
        writer = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120)
        )
        for _ in range(10):
            writer.write(np.zeros((120, 160, 3), np.uint8))
        writer.release()
        with source.open("rb") as video:
            uploaded = client.post(
                "/api/videos", files={"file": ("test.avi", video, "video/x-msvideo")}
            )
        assert uploaded.status_code == 200, uploaded.text
        vid = uploaded.json()
        assert vid["total_frames"] == 10
        if not model["available"]:
            blocked = client.post(
                "/api/sessions",
                json={
                    "order": order,
                    "video_id": vid["id"],
                    "mode": "real",
                    "roi": [[0, 0], [1, 0], [1, 1], [0, 1]],
                },
            )
            assert blocked.status_code == 422
        response = client.post(
            "/api/sessions",
            json={
                "order": order,
                "mode": "simulation",
                "roi": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "auto_advance": True,
            },
        )
        assert response.status_code == 200, response.text
        sid = response.json()["id"]
        base = f"/api/sessions/{sid}"
        deadline = time.monotonic() + 30
        paused = False
        while time.monotonic() < deadline:
            state = client.get(base).json()
            if state["frame_number"] >= 2 and not paused:
                assert (
                    client.post(base + "/control", json={"action": "pause"}).status_code
                    == 200
                )
                time.sleep(0.7)
                snapshot = client.get(base).json()
                assert snapshot["status"] == "paused"
                time.sleep(0.2)
                assert (
                    client.get(base).json()["frame_number"] == snapshot["frame_number"]
                )
                assert (
                    client.post(
                        base + "/control", json={"action": "resume"}
                    ).status_code
                    == 200
                )
                paused = True
            if state["status"] in ("completed", "error"):
                break
            time.sleep(0.2)
        assert state["status"] == "completed", state.get("error")
        assert state["result"] == "Correcto" and state["total_detected"] == 8
        assert state["resolved_alerts"] == 2 and state["video_progress"] == 1
        assert all(e["time"] <= state["video_time"] for e in state["events"])
        for kind, suffix in [
            ("report", "json"),
            ("events", "json"),
            ("csv", "csv"),
            ("video", "avi"),
        ]:
            response = client.get(base + "/download/" + kind)
            assert response.status_code == 200 and response.content
            (output / f"{kind}.{suffix}").write_bytes(response.content)
        capture = cv2.VideoCapture(str(output / "video.avi"))
        assert capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 24
        capture.release()
        summary = dict(
            health="ok",
            frontend="ok",
            video_upload="ok",
            missing_model_blocked=not model["available"],
            simulation_result=state["result"],
            inventory=state["inventory"],
            resolved_alerts=state["resolved_alerts"],
            controls="pause/resume verified",
            downloads=["report.json", "events.json", "csv.csv", "video.avi"],
        )
        (output / "smoke-result.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
