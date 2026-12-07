"""Extend the current YOLO26s dataset with reviewed, grouped synthetic scenes."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "outputs/v2/datasets"
BASE = DATASETS / "trainval_yolo26s_targeted"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def views(image):
    yield "original", image
    yield "low_light", cv2.convertScaleAbs(image, alpha=0.62)
    yield "bright", cv2.convertScaleAbs(image, alpha=1.12, beta=17)
    kernel = np.zeros((9, 9), np.float32)
    kernel[4] = 1 / 9
    yield "motion", cv2.filter2D(image, -1, kernel)
    height, width = image.shape[:2]
    small = cv2.resize(image, (width // 3, height // 3), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 32])
    assert ok
    yield "compressed", cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_COLOR), (width, height))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--originals-only", action="store_true",
                        help="Use one reviewed image per new scene for the ablation.")
    parser.add_argument("--dense-review", type=Path,
                        help="Include a separately reviewed set of dense mixed pallets.")
    args = parser.parse_args()
    scenes = json.loads(args.review.read_text(encoding="utf-8"))
    assert len(scenes) == 12
    assert sorted(row["scenario"] for row in scenes) == sorted(
        ["two_faces", "stack", "occlusion", "negative"] * 3
    )
    sources = [(args.review.parent, scene) for scene in scenes]
    if args.dense_review:
        dense = json.loads(args.dense_review.read_text(encoding="utf-8"))
        assert dense and all(row["scenario"] == "dense_mixed" for row in dense)
        sources.extend((args.dense_review.parent, scene) for scene in dense)
    assert len(sources) == len({scene["id"] for _, scene in sources})
    manifest = json.loads((BASE / "split_manifest.json").read_text(encoding="utf-8"))
    protected = {row["sha256"] for row in manifest}
    for folder in ("comparison_original", "difficult_test"):
        protected.update(
            digest(path) for path in (DATASETS / folder / "images").rglob("*") if path.is_file()
        )
    reviewed = []
    for folder, scene in sources:
        source = folder / scene["image"]
        sha = digest(source)
        assert sha not in protected, source
        protected.add(sha)
        image = cv2.imread(str(source))
        assert image is not None, source
        height, width = image.shape[:2]
        if scene["scenario"] == "dense_mixed":
            assert len(scene["boxes"]) >= 4 and len({box[0] for box in scene["boxes"]}) >= 2
        else:
            assert len(scene["boxes"]) == {"negative": 0, "stack": 2}.get(scene["scenario"], 1)
        lines = []
        for cls, x1, y1, x2, y2 in scene["boxes"]:
            assert cls in (0, 1, 2) and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
            coords = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
            lines.append(f"{cls} " + " ".join(f"{value:.8f}" for value in coords) + "\n")
        reviewed.append((scene, image, sha, "".join(lines)))

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("images", "labels"):
        shutil.copytree(BASE / folder, output / folder, ignore=shutil.ignore_patterns("*.cache"))
    for scene, image, sha, label in reviewed:
        variants = (("original", image),) if args.originals_only else views(image)
        for variant, pixels in variants:
            name = f"hard_scene_{scene['id']}__{variant}"
            img = output / "images/train" / f"{name}.jpg"
            txt = output / "labels/train" / f"{name}.txt"
            assert cv2.imwrite(str(img), pixels, [cv2.IMWRITE_JPEG_QUALITY, 94])
            txt.write_text(label, encoding="utf-8")
            manifest.append(dict(filename=img.name, group=f"hard-scene-{scene['id']}",
                                 split="train", scenario=scene["scenario"], transform=variant,
                                 parent_sha256=sha, sha256=digest(img), label_sha256=digest(txt)))
    config = yaml.safe_load((BASE / "data.yaml").read_text(encoding="utf-8"))
    config["path"] = str(output)
    (output / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
