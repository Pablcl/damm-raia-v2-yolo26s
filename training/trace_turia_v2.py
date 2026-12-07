"""Trace detector and counter evidence on a previously used development video."""
import json
from pathlib import Path
import sys
import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"backend"))
from app.counting import EventCounter, center
from app.detection import Detector

OUT=ROOT/"outputs/v2/diagnosis-turia"
OUT.mkdir(exist_ok=True)
roi=json.loads((ROOT/"outputs/2d10e1bc97454abfb21e1fcd9af30fa5/report.json").read_text(encoding="utf-8"))["roi"]
video=ROOT/"outputs/v2/system/Worker_loading_crates_onto_pallet_1103f431.mp4"

def trace(name, weights, size, multi, threshold):
    detector=Detector(dict(weights=ROOT/weights,path=weights,version=name,imgsz=size,multiscale=multi))
    torch.set_num_threads(3)
    detector.minimum_confidence=threshold
    counter=EventCounter(roi,{"min_confidence":threshold})
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    assert cap.isOpened() and fps>0
    frames=[]
    try:
        for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
            ok,image=cap.read()
            assert ok
            det=detector.process(image)
            t=i/fps
            events=counter.update(det,t)
            frames.append(dict(n=i+1,t=t, detections=[
                dict(track=d.track_id,sku=d.sku,conf=round(d.confidence,3),box=d.box,
                     inside=counter.in_load_zone(d.box), uid=counter.aliases.get(d.track_id))
                for d in det],
                turia=[dict(id=b.uid,track=b.tracker_id,state=b.state,stable=b.stable_frames,
                            since=b.stable_since,seen=b.last_seen,box=b.box)
                       for b in counter.boxes.values() if b.sku=="SKU-002"],
                events=events))
    finally:
        cap.release()
    (OUT/f"{name}.json").write_text(json.dumps(frames,indent=2,ensure_ascii=False),encoding="utf-8")
    print(name, [(a["t"],e["box_id"]) for a in frames for e in a["events"] if e["kind"]=="placed" and e["sku"]=="SKU-002"],flush=True)

if __name__=="__main__":
    trace("baseline","models/best_v1.pt",512,True,.5)
    trace("plus150","models/candidates/yolo26m-plus150.pt",320,False,.5)