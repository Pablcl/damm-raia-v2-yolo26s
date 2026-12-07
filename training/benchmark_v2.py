"""Measure runtime on the same recorded clip, without activating a candidate."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time

import cv2
import psutil
import torch
from evaluate_counting import evaluate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.detection import Detector
from app.counting import EventCounter
from app.orders import Order
from app.verification import Verification


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / max(union, 1e-9)


class FrameDiagnostics:
    """Compare pre-tracker boxes and tracked boxes to sampled physical identities."""

    def __init__(self, detector, references, confidence, trace=False):
        self.references = references
        self.confidence = confidence
        self.index = 0
        self.raw = []
        self.frames = []
        self.last_id = {}
        self.products = detector.products
        self.trace = trace
        self.trace_frames = []
        if references or trace:
            detector.model.add_callback("on_predict_postprocess_end", self.capture)

    def capture(self, predictor):
        if not self.trace and str(self.index) not in self.references:
            return
        boxes = predictor.results[0].boxes
        self.raw = [
            dict(sku=self.products[int(cls)]["sku"], confidence=conf, box=box)
            for cls, conf, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist())
        ]

    def match(self, predictions, reference, track=False):
        remaining = list(reference)
        counts = {}
        for pred in sorted(predictions, key=lambda row: row["confidence"], reverse=True):
            if pred["confidence"] < self.confidence:
                continue
            sku = pred["sku"]
            tally = counts.setdefault(sku, Counter())
            score, index = max(
                ((iou(pred["box"], box["box"]), i) for i, box in enumerate(remaining)
                 if box["sku"] == sku),
                default=(0, -1),
            )
            if score < 0.5:
                tally["fp"] += 1
                continue
            target = remaining.pop(index)["identity"]
            tally["tp"] += 1
            if track:
                old = self.last_id.get(target)
                if old is not None and old != pred["track"]:
                    tally["id_changes"] += 1
                self.last_id[target] = pred["track"]
        for box in remaining:
            counts.setdefault(box["sku"], Counter())["fn"] += 1
        return counts

    def record(self, tracked, timestamp):
        reference = self.references.get(str(self.index))
        if reference is not None:
            predictions = [
                dict(sku=d.sku, confidence=d.confidence, box=d.box, track=d.track_id)
                for d in tracked
            ]
            self.frames.append(dict(frame=self.index, time=timestamp,
                                    detector=self.match(self.raw, reference),
                                    tracker=self.match(predictions, reference, track=True)))
        self.index += 1

    def record_trace(self, tracked, counter, events, timestamp):
        if self.trace:
            self.trace_frames.append(dict(
                frame=self.index - 1, time=timestamp, detections=self.raw,
                tracks=[dict(track=d.track_id, sku=d.sku, confidence=d.confidence, box=d.box,
                             color_sku=d.color_sku, inside=counter.in_load_zone(d.box),
                             inventory_id=counter.aliases.get(d.track_id)) for d in tracked],
                inventory=[dict(id=b.uid, track=b.tracker_id, sku=b.sku, state=b.state,
                                counted=b.counted, exit_frames=b.exit_frames, box=b.box,
                                last_seen=b.last_seen) for b in counter.boxes.values()],
                events=events,
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--confidence", type=float, default=.5)
    parser.add_argument("--single-scale", action="store_true")
    parser.add_argument("--nms-iou", type=float, help="Test the one-to-many head with this NMS IoU.")
    parser.add_argument("--roi", type=Path)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--trace", action="store_true", help="Include full per-frame diagnostics.")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--order", type=Path, default=ROOT/"examples/order.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Usa una nueva ruta de resultados.")
    if args.nms_iou is not None and not (args.single_scale and 0 < args.nms_iou <= 1):
        parser.error("--nms-iou requiere --single-scale y un IoU en (0, 1].")
    cfg = dict(weights=args.weights.resolve(), path=str(args.weights), version="benchmark",
               imgsz=args.imgsz, multiscale=not args.single_scale)
    start = time.perf_counter()
    detector = Detector(cfg)
    if args.nms_iou is not None:
        detector.model.overrides.update(nms=True, iou=args.nms_iou)
    torch.set_num_threads(args.threads)
    detector.minimum_confidence = args.confidence
    truth = json.loads(args.truth.read_text(encoding="utf-8")) if args.truth else None
    diagnostics = FrameDiagnostics(detector, (truth or {}).get("frame_reference", {}),
                                   args.confidence, args.trace)
    load_seconds = time.perf_counter()-start
    roi = [[.12,.22],[.88,.22],[.95,.94],[.05,.94]]
    if args.roi:
        roi = json.loads(args.roi.read_text(encoding="utf-8"))
        if isinstance(roi, dict):
            roi = roi["roi"]
    counter = EventCounter(roi, {"min_confidence":args.confidence})
    ledger = Verification(Order.model_validate_json(args.order.read_text(encoding="utf-8")), check_sequence=False)
    cap = cv2.VideoCapture(str(args.video))
    process = psutil.Process()
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or not cap.isOpened():
        raise ValueError(f"Vídeo inválido: {args.video}")
    start = time.perf_counter()
    cpu = process.cpu_times()
    rss = process.memory_info().rss
    elapsed = []
    detected_ids = set()
    detections = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            before = time.perf_counter()
            tracked = detector.process(frame)
            diagnostics.record(tracked, len(elapsed)/fps)
            detected_ids.update(d.track_id for d in tracked)
            detections += len(tracked)
            events = counter.update(tracked, len(elapsed)/fps)
            for event in events:
                ledger.apply(event)
            elapsed.append(time.perf_counter()-before)
            diagnostics.record_trace(tracked, counter, events, (len(elapsed)-1)/fps)
            rss = max(rss, process.memory_info().rss)
    finally:
        cap.release()
    total = time.perf_counter()-start
    end_cpu = process.cpu_times()
    if not elapsed:
        raise ValueError("Vídeo sin fotogramas")
    end_to_end = bool(detector.model.predictor.model.end2end)
    if args.nms_iou is not None and end_to_end:
        raise RuntimeError("El backend no activó la rama con NMS.")
    final_time = (len(elapsed)-1)/fps
    for event in counter.closing_events(final_time):
        ledger.apply(event)
    ledger.finish(final_time)
    metrics = dict(
        video=str(args.video), model=detector.info, frames=len(elapsed), seconds=total,
        fps=len(elapsed)/total, load_seconds=load_seconds, rss_max_sampled_mib=rss/2**20,
        cpu_percent=100*((end_cpu.user-cpu.user)+(end_cpu.system-cpu.system))/total,
        median_ms=statistics.median(elapsed)*1000, p95_ms=sorted(elapsed)[int(.95*(len(elapsed)-1))]*1000,
        device=detector.device, unique_track_ids=len(detected_ids), detections=detections,
        min_confidence=args.confidence, roi=roi, verification=ledger.snapshot(),
        end_to_end=end_to_end, nms_iou=args.nms_iou,
    )
    if truth is not None:
        metrics["event_metrics"]=evaluate(truth,metrics["verification"],1.5)
    if diagnostics.frames:
        metrics["sampled_frame_diagnostics"] = diagnostics.frames
    if args.trace:
        metrics["frame_trace"] = diagnostics.trace_frames
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k, v in metrics.items()
           if k not in ("verification", "sampled_frame_diagnostics", "frame_trace")},
          flush=True)

if __name__ == "__main__":
    main()
