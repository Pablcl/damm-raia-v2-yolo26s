"""Exercise the V2 HTTP and frame contracts on an isolated local server."""
import argparse
import base64
import json
from pathlib import Path
import time

import cv2
import numpy as np
import requests

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8001")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--roi", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = requests.Session()
    def get(path):
        response = client.get(args.url+path, timeout=30)
        response.raise_for_status()
        return response
    def post(path, **kwargs):
        response = client.post(args.url+path, timeout=60, **kwargs)
        response.raise_for_status()
        return response.json()
    assert "<html" in get("/").text.lower()
    model = get("/api/model").json()
    assert model["available"], model
    with args.video.open("rb") as file:
        video = post("/api/videos",files={"file":(args.video.name,file)})
    order = get("/api/example").json()
    order["items"] = [dict(order["items"][0],quantity=1)]
    roi = [[.12,.22],[.88,.22],[.95,.94],[.05,.94]]
    if args.roi:
        roi = json.loads(args.roi.read_text(encoding="utf-8"))
        if isinstance(roi, dict):
            roi = roi["roi"]
    sid = post("/api/sessions",json=dict(order=order,video_id=video["id"],roi=roi))["id"]
    path = "/api/sessions/"+sid
    after = 0
    updates = 0
    statuses = set()
    examples = {}
    deadline = time.monotonic()+240
    while time.monotonic() < deadline:
        reply = get(f"{path}/ar?after={after}").json()
        if frame := reply["frame"]:
            assert frame["number"] > after
            after = frame["number"]
            updates += 1
            image = cv2.imdecode(np.frombuffer(base64.b64decode(frame["jpeg"]), np.uint8), cv2.IMREAD_COLOR)
            assert image is not None
            for mark in frame["markers"]:
                statuses.add(mark["status"])
                examples.setdefault(mark["status"],after)
                assert len(mark["box"]) == 4 and all(0 <= v <= 1 for v in mark["box"])
        if reply["status"] in ("completed","error"):
            break
        time.sleep(.15)
    assert reply["status"] == "completed", reply["error"]
    state = get(path).json()
    assert after == video["total_frames"] == state["frame_number"]
    assert state["finalized"]
    for kind in ("report","events","csv","video"):
        assert get(f"{path}/download/{kind}").content
    result=dict(session_id=sid, model=model, video=video, updates=updates, markers=sorted(statuses),
                first_marker_frame=examples,result=state["result"], inventory=state["inventory"],
                counters={key:state[key] for key in ("placed","removed","error_alerts","review_alerts")})
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(result,flush=True)

if __name__ == "__main__":
    main()