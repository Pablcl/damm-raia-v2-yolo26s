"""Render untrusted candidates and materialize ONLY explicit visual-review decisions."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/annotation_v1"


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return intersection / max(
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection,
        1e-9,
    )


def build():
    raw = json.loads((OUT / "proposals.json").read_text())
    records = []
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    for index, path in enumerate(sorted((ROOT / "dataset").glob("*.png"))):
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        candidates = []
        for b in sorted(raw.get(path.name, []), key=lambda b: -b["confidence"]):
            coords = b["xyxy"]
            if b["confidence"] < 0.30 or any(
                iou(coords, c["xyxy"]) > 0.45 for c in candidates
            ):
                continue
            x1, y1, x2, y2 = [max(0, min(1, v)) for v in coords]
            crop = im[
                int(y1 * h) : max(int(y1 * h) + 1, int(y2 * h)),
                int(x1 * w) : max(int(x1 * w) + 1, int(x2 * w)),
            ]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            red = np.mean(
                ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 168))
                & (hsv[:, :, 1] > 90)
                & (hsv[:, :, 2] > 45)
            )
            yellow = np.mean(
                (hsv[:, :, 0] >= 14)
                & (hsv[:, :, 0] < 40)
                & (hsv[:, :, 1] > 100)
                & (hsv[:, :, 2] > 65)
            )
            cls = 0 if red > 0.13 and red > yellow else 2 if yellow > 0.16 else 1
            candidates.append(
                dict(class_id=cls, xyxy=[x1, y1, x2, y2], confidence=b["confidence"])
            )
        records.append(dict(index=index, filename=path.name, candidates=candidates))
    (OUT / "candidates.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    for batch in range((len(records) + 8) // 9):
        sheet = Image.new("RGB", (1350, 990), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(records[batch * 9 : (batch + 1) * 9]):
            im = (
                Image.open(ROOT / "dataset" / r["filename"])
                .convert("RGB")
                .resize((445, 300))
            )
            d = ImageDraw.Draw(im)
            for j, b in enumerate(r["candidates"]):
                x1, y1, x2, y2 = b["xyxy"]
                color = ["#ff3344", "#00e5ff", "#ffe000"][b["class_id"]]
                d.rectangle(
                    (x1 * 445, y1 * 300, x2 * 445, y2 * 300), outline=color, width=2
                )
                d.text(
                    (x1 * 445 + 2, y1 * 300 + 2),
                    f"{j}:{'DTC'[b['class_id']]}",
                    font=font,
                    fill=color,
                    stroke_width=1,
                    stroke_fill="black",
                )
            x = i % 3 * 450
            y = i // 3 * 330
            sheet.paste(im, (x, y))
            draw.text(
                (x + 4, y + 303),
                f"{r['index']:03d} {r['filename']}",
                font=font,
                fill="black",
            )
        sheet.save(OUT / f"review_{batch:02d}.jpg", quality=94)
    print("Rendered", len(records), "images")


def materialize():
    records = json.loads((OUT / "candidates.json").read_text())
    decisions = json.loads((OUT / "decisions.json").read_text())
    labels = ROOT / "annotations/v1/labels"
    labels.mkdir(parents=True, exist_ok=True)
    report = []
    for r in records:
        decision = decisions.get(str(r["index"]))
        if decision is None:
            report.append(
                r | dict(status="review_required", reason="Sin revisión visual final.")
            )
            continue
        if "exclude" in decision:
            report.append(
                r | dict(status="review_required", reason=decision["exclude"])
            )
            continue
        selected = decision.get("keep", list(range(len(r["candidates"]))))
        boxes = [dict(r["candidates"][i]) for i in selected]
        for key, value in decision.get("classes", {}).items():
            boxes[selected.index(int(key))]["class_id"] = int(value)
        for b in decision.get("add", []):
            boxes.append(dict(class_id=b[0], xyxy=b[1:]))
        if not boxes and not decision.get("negative"):
            raise ValueError(
                f"Empty label without explicit reviewed-negative decision: {r['filename']}"
            )
        lines = []
        for b in boxes:
            x1, y1, x2, y2 = b["xyxy"]
            if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
                raise ValueError(r["filename"])
            lines.append(
                f"{b['class_id']} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
            )
        (labels / Path(r["filename"]).with_suffix(".txt")).write_text(
            "\n".join(lines), encoding="utf-8"
        )
        report.append(
            dict(
                index=r["index"],
                filename=r["filename"],
                status="accepted",
                boxes=boxes,
                method="AI visual review of generic proposals with explicit corrections",
                note=decision.get(
                    "note", "Reviewed contour, product and completeness."
                ),
            )
        )
    destination = ROOT / "annotations/v1/review.json"
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "Accepted",
        sum(r["status"] == "accepted" for r in report),
        "Review required",
        sum(r["status"] != "accepted" for r in report),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["render", "materialize"])
    args = p.parse_args()
    build() if args.action == "render" else materialize()
