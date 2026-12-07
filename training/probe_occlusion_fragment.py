"""Offline-only experiment for partial reappearance behind a counted crate."""
import json
from pathlib import Path
import math
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.color_support import crate_color
from app.counting import Detection, EventCounter, center

OUT = ROOT / "outputs/v2/diagnosis-turia"
COLORS = {"red":"SKU-001", "dark":"SKU-002", "yellow":"SKU-003"}

def area(box):
    return max(0,box[2]-box[0])*max(0,box[3]-box[1])

def intersection(a,b):
    return area((max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])))

class FragmentProbe(EventCounter):
    """Suppress a fragment only while its independently counted occluder is visible."""
    def matching_fragment(self, det, current):
        obj = self.boxes.get(self.aliases.get(det.track_id))
        if obj and (obj.counted or obj.seen_outside or obj.observed_motion):
            return None
        path = self.track_paths.get(det.track_id, ())
        if any(not entry[2] or math.dist(entry[1], center(det.box))>self.config["stability_distance"]
               for entry in path):
            return None
        pixels=area(det.box)
        if pixels<=0 or not self.in_load_zone(det.box):
            return None
        matches=[]
        for box in self.boxes.values():
            if box.state!="covered" or box.sku!=det.sku or not box.deposited_box:
                continue
            if box.tracker_id in current:
                continue
            cover=self.boxes.get(box.covered_by)
            if not cover or cover.sku==box.sku or cover.tracker_id not in current:
                continue
            if pixels<=.65*area(box.deposited_box) and intersection(det.box,box.deposited_box)>=.90*pixels:
                matches.append(box.uid)
        return matches[0] if len(matches)==1 else None

    def update(self, detections, timestamp):
        current={d.track_id for d in detections if d.confidence>=self.config["min_confidence"]}
        kept=[]
        for det in detections:
            uid=self.matching_fragment(det,current)
            if uid is None:
                kept.append(det)
            else:
                self.suppressed.append(dict(time=timestamp,track_id=det.track_id,box_id=uid))
        return super().update(kept,timestamp)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.suppressed=[]

def replay(trace, roi, video, counter_cls, threshold):
    counter=counter_cls(roi,{"min_confidence":threshold})
    cap=cv2.VideoCapture(str(video))
    events=[]
    try:
        for frame in trace:
            ok,image=cap.read()
            assert ok
            det=[Detection(d["track"],d["sku"],d["conf"],tuple(d["box"]),
                           COLORS.get(crate_color(image,d["box"]))) for d in frame["detections"]]
            events += counter.update(det,frame["t"])
    finally:
        cap.release()
    return dict(events=events,suppressed=getattr(counter,"suppressed",[]))

def main():
    audit=ROOT/"outputs/v2/audit/yolo26s-targeted"
    truth=json.loads((audit/"tercer-clip-truth.json").read_text(encoding="utf-8"))
    roi=json.loads((audit/"tercer-clip-roi.json").read_text())
    trace=json.loads((OUT/"third-yolo26s-campaign.json").read_text(encoding="utf-8"))
    data={name:replay(trace,roi,ROOT/truth["source"],cls,.25) for name,cls in
          (("baseline",EventCounter),("probe",FragmentProbe))}
    (OUT/"third-fragment-offline.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    for name,row in data.items():
        print(name,[(e["sku"],round(e["time"],2)) for e in row["events"] if e["kind"]=="placed"],len(row["suppressed"]))

if __name__=="__main__":
    main()