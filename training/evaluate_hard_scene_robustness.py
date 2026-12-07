"""Compare all three candidates on controlled degradations of the development split."""

import argparse
import json

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from evaluate import fixed_threshold_metrics
from run_hard_scenes_pilot import DATA, FROZEN, PILOT

BASE = DATA / "trainval_yolo26s_targeted"
SCENARIOS = ("underexposure", "diagonal_motion", "low_resolution")


def degrade(image, scenario, rng):
    if scenario == "underexposure":
        noise = rng.normal(0, 3.5, image.shape[:2])[..., None]
        channels = np.array([0.60, 0.53, 0.47])
        return np.clip(image.astype(np.float32) * channels + noise, 0, 255).astype(np.uint8)
    if scenario == "diagonal_motion":
        kernel = np.eye(11, dtype=np.float32) / 11
        return cv2.filter2D(image, -1, kernel)
    height, width = image.shape[:2]
    small = cv2.resize(image, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    ok, blob = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 26])
    assert ok
    return cv2.resize(cv2.imdecode(blob, cv2.IMREAD_COLOR), (width, height))


def build(scenario, output, images):
    image_dir = output / "images/val"
    label_dir = output / "labels/val"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for idx, path in enumerate(images):
        image = cv2.imread(str(path))
        assert image is not None, path
        frame = degrade(image, scenario, np.random.default_rng(42 + idx))
        label = (BASE / "labels/val" / path.with_suffix(".txt").name).read_bytes()
        (label_dir / path.with_suffix(".txt").name).write_bytes(label)
        assert cv2.imwrite(str(image_dir / path.with_suffix(".png").name), frame)
    config = yaml.safe_load((BASE / "data.yaml").read_text(encoding="utf-8"))
    config["path"] = str(output.resolve())
    config["train"] = str((BASE / "images/train").resolve())
    path = output / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followups", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    images = sorted(p for p in (BASE / "images/val").iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert images
    output = PILOT / "robustness-dev"
    scenario_data = {mode: build(mode, output / "datasets" / mode, images) for mode in SCENARIOS}
    report = {}
    names = ("originals-only", "dense-mixed") if args.followups else ("frozen", "control", "augmented")
    for name in names:
        weights = FROZEN if name == "frozen" else PILOT / name / "weights/best.pt"
        model = YOLO(weights)
        model_data = {}
        for scenario, path in scenario_data.items():
            assets = output / name / scenario
            assets.mkdir(exist_ok=True, parents=True)
            row = fixed_threshold_metrics(model, path, "val", 416, "cpu", assets)
            model_data[scenario] = row
            print(name, scenario, row["counts"], flush=True)
        report[name] = model_data
    filename = "followup-results.json" if args.followups else "results.json"
    (output / filename).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
