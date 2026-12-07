"""Prepare isolated V2 experiment splits from the reviewed V1 release."""
import hashlib
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/dataset_v1"
DATA = ROOT / "outputs/v2/datasets"
NAMES = {0: "DAMM", 1: "TURIA", 2: "CACAOLAT"}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(rows):
    splits = {}
    for row in rows:
        name, split = row["filename"], row["split"]
        image = SOURCE / "images" / split / name
        label = SOURCE / "labels" / split / Path(name).with_suffix(".txt")
        if digest(image) != row["sha256"] or digest(label) != row["label_sha256"]:
            raise ValueError(f"Original alterado: {name}")
        for key in ("group", "sha256"):
            previous = splits.setdefault((key, row[key]), split)
            if previous != split:
                raise ValueError(f"Grupo o duplicado entre particiones: {name}")
        lines = label.read_text().splitlines()
        if len(set(lines)) != len(lines):
            raise ValueError(f"Cajas repetidas: {name}")
        for line in lines:
            c, x, y, w, h = map(float, line.split())
            if c not in NAMES or not (w > 0 and h > 0 and -.00001 <= x-w/2 <= x+w/2 <= 1.00001 and -.00001 <= y-h/2 <= y+h/2 <= 1.00001):
                raise ValueError(f"Etiqueta inválida: {name}: {line}")

def transform(image, rng, mode):
    if mode == "light":
        image = np.clip(image.astype(np.float32) * np.array([rng.uniform(.72, 1.15), rng.uniform(.72, 1.15), rng.uniform(.72, 1.15)]) + rng.integers(-15, 5), 0, 255).astype(np.uint8)
    elif mode == "video":
        h, w = image.shape[:2]
        small = cv2.resize(image, (max(2, w//2), max(2, h//2)), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 55))])
        if not ok:
            raise OSError("No se pudo comprimir")
        image = cv2.resize(cv2.imdecode(data, cv2.IMREAD_COLOR), (w, h))
    elif mode == "motion":
        kernel = np.eye(5, dtype=np.float32) / 5
        image = cv2.filter2D(image, -1, kernel)
    return image

def prepare(name, rows, extra=False, include_test=False):
    folder = DATA / name
    if folder.exists():
        raise FileExistsError(folder)
    copies = []
    for row in rows:
        split, filename = row["split"], row["filename"]
        images, labels = folder / "images" / split, folder / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        source_image = SOURCE / "images" / split / filename
        source_label = SOURCE / "labels" / split / Path(filename).with_suffix(".txt")
        shutil.copyfile(source_image, images / filename)
        shutil.copyfile(source_label, labels / source_label.name)
        copies.append(row)
        if extra and split == "train":
            seed = int(row["sha256"][:12], 16)
            rng = np.random.default_rng(seed)
            mode = ["light", "video", "motion"][seed % 3]
            image = cv2.imread(str(source_image))
            variant = source_image.stem + "__" + mode + ".png"
            if not cv2.imwrite(str(images / variant), transform(image, rng, mode)):
                raise OSError(variant)
            new_label = labels / Path(variant).with_suffix(".txt")
            shutil.copyfile(source_label, new_label)
            copies.append(dict(row, filename=variant, parent=filename, transform=mode, seed=seed, sha256=digest(images / variant)))
    config = dict(path=str(folder), train="images/train", val="images/val", names=NAMES)
    if include_test:
        config["test"] = "images/test"
    (folder / "data.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (folder / "split_manifest.json").write_text(json.dumps(copies, indent=2), encoding="utf-8")
    print(name, {part: sum(r["split"] == part for r in copies) for part in ("train", "val", "test")})

def main():
    rows = json.loads((SOURCE / "split_manifest.json").read_text(encoding="utf-8"))
    validate(rows)
    experiment = [r for r in rows if r["split"] != "test"]
    rng = random.Random(42)
    pilot = []
    for split, limit in (("train", 12), ("val", 6)):
        pool = sorted((r for r in experiment if r["split"] == split), key=lambda r:r["filename"])
        while True:
            sample = rng.sample(pool, limit)
            classes = set()
            for row in sample:
                label = SOURCE / "labels" / split / Path(row["filename"]).with_suffix(".txt")
                classes.update(int(line.split()[0]) for line in label.read_text().splitlines())
            if classes == set(NAMES):
                pilot.extend(sample)
                break
    prepare("pilot", pilot)
    prepare("original_trainval", experiment)
    prepare("expanded_trainval", experiment, extra=True)
    prepare("comparison_original", rows, include_test=True)

if __name__ == "__main__":
    main()