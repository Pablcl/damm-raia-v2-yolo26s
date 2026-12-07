"""Create a reproducible, immutable-source snapshot from explicitly accepted reviews."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--review", type=Path, default=ROOT / "annotations/v1/review.json")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/dataset_v1_source")
    args = p.parse_args()
    if args.output.exists():
        p.error("La instantánea ya existe; usa una nueva ruta.")
    reviews = json.loads(args.review.read_text(encoding="utf-8"))
    signatures = []
    for r in reviews:
        file = ROOT / "dataset" / r["filename"]
        raw = file.read_bytes()
        im = cv2.imread(str(file))
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        tiny = cv2.resize(gray, (9, 8))
        bits = (tiny[:, 1:] > tiny[:, :-1]).flatten()
        dhash = int("".join("1" if b else "0" for b in bits), 2)
        low = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].flatten()[
            1:
        ]
        phash = int("".join("1" if b else "0" for b in low > np.median(low)), 2)
        signatures.append(
            dict(
                filename=r["filename"],
                sha256=hashlib.sha256(raw).hexdigest(),
                dhash=dhash,
                phash=phash,
            )
        )
    parent = list(range(len(signatures)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = []
    for i, a in enumerate(signatures):
        for j, b in enumerate(signatures[:i]):
            if (
                a["sha256"] == b["sha256"]
                or (a["dhash"] ^ b["dhash"]).bit_count() <= 6
                or (a["phash"] ^ b["phash"]).bit_count() <= 8
            ):
                parent[find(i)] = find(j)
                links.append([a["filename"], b["filename"]])
    source_groups = {}
    for i, review in enumerate(reviews):
        group = review.get("source_group")
        if group:
            if group in source_groups:
                parent[find(i)] = find(source_groups[group])
            else:
                source_groups[group] = i
    for i, r in enumerate(signatures):
        r["group"] = f"scene-{find(i):03d}"
    args.output.mkdir(parents=True)
    images = args.output / "images"
    labels = args.output / "labels"
    images.mkdir()
    labels.mkdir()
    groups = []
    for r, sig in zip(reviews, signatures):
        if r["status"] != "accepted":
            continue
        shutil.copy2(ROOT / "dataset" / r["filename"], images / r["filename"])
        source_label = (
            args.review.parent / "labels" / Path(r["filename"]).with_suffix(".txt")
        )
        shutil.copy2(source_label, labels / source_label.name)
        groups.append(dict(filename=r["filename"], group=sig["group"]))
    with (args.output / "groups.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "group"])
        writer.writeheader()
        writer.writerows(groups)
    (args.output / "source_integrity.json").write_text(
        json.dumps(signatures, indent=2), encoding="utf-8"
    )
    (args.output / "similarity_links.json").write_text(
        json.dumps(links, indent=2), encoding="utf-8"
    )
    review_output = args.review.parent / "verification_sheets"
    review_output.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    corrected = [
        r
        for r in reviews
        if r["status"] == "accepted"
        and r["filename"]
        in {
            reviews[int(i)]["filename"]
            for i, d in json.loads(
                (args.review.parent / "decisions.json").read_text()
            ).items()
            if d.get("add")
        }
    ]
    for batch in range((len(corrected) + 8) // 9):
        sheet = Image.new("RGB", (1350, 990), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(corrected[batch * 9 : (batch + 1) * 9]):
            im = (
                Image.open(ROOT / "dataset" / r["filename"])
                .convert("RGB")
                .resize((445, 300))
            )
            d = ImageDraw.Draw(im)
            for b in r["boxes"]:
                x1, y1, x2, y2 = b["xyxy"]
                color = ["#ff3344", "#00e5ff", "#ffe000"][b["class_id"]]
                d.rectangle(
                    (x1 * 445, y1 * 300, x2 * 445, y2 * 300), outline=color, width=2
                )
                d.text(
                    (x1 * 445 + 2, y1 * 300 + 2),
                    "DTC"[b["class_id"]],
                    font=font,
                    fill=color,
                    stroke_width=1,
                    stroke_fill="black",
                )
            x = i % 3 * 450
            y = i // 3 * 330
            sheet.paste(im, (x, y))
            draw.text(
                (x + 3, y + 304),
                f"{r['index']:03d} {r['filename']}",
                font=font,
                fill="black",
            )
        sheet.save(review_output / f"corrected_{batch:02d}.jpg", quality=94)
    print(
        json.dumps(
            dict(
                approved=len(groups),
                groups=len({g["group"] for g in groups}),
                similarity_links=len(links),
                corrected=len(corrected),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
