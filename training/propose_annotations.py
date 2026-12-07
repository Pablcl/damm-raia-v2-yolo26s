"""Generate untrusted annotation proposals, NEVER approved training labels.

YOLO-World provides generic crate locations. Brand assignments and completeness
must be visually reviewed. The generic model is never integrated into the app.
"""

import argparse
import json
import os
from pathlib import Path
import torch
from ultralytics import YOLOWorld


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, default=Path("dataset"))
    p.add_argument("--output", type=Path, default=Path("outputs/annotation_v1"))
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(6)
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(
        [
            "red plastic bottle crate",
            "black plastic bottle crate",
            "yellow plastic bottle crate",
        ]
    )
    files = sorted(
        p
        for p in args.images.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if args.limit:
        files = files[:: max(1, len(files) // args.limit)][: args.limit]
    path = args.output / "proposals.json"
    proposals = json.loads(path.read_text()) if path.exists() else {}
    for i, file in enumerate(files):
        if file.name in proposals:
            continue
        result = model.predict(
            str(file),
            imgsz=768,
            conf=0.12,
            iou=0.4,
            agnostic_nms=True,
            device="cpu",
            verbose=False,
        )[0]
        proposals[file.name] = [
            dict(
                class_id=int(b.cls.item()),
                confidence=float(b.conf.item()),
                xyxy=b.xyxyn[0].tolist(),
            )
            for b in result.boxes
        ]
        path.write_text(json.dumps(proposals, indent=2), encoding="utf-8")
        print(
            f"{i + 1}/{len(files)} {file.name}: {len(result.boxes)} proposals",
            flush=True,
        )


if __name__ == "__main__":
    main()
