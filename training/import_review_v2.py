"""Import manually reviewed annotations and record their split provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/v2"
RESERVED = {
    "agent01_negative_0005.png", "agent04_difficult_low_0006.png",
    "agent02_same_p1_0003.png", "realistic_017.png", "img_007.png",
    "agent05_occlusion_0016.png", "img_012.png", "agent04_difficult_low_0026.png",
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate_boxes(label):
    lines = label.read_text().splitlines()
    if len(set(lines)) != len(lines):
        raise ValueError(f"{label}: etiqueta duplicada")
    for line in lines:
        cls, x, y, w, h = map(float, line.split())
        if cls not in (0, 1, 2) or not (w > 0 and h > 0 and -1e-5 <= x-w/2 <= x+w/2 <= 1+1e-5 and -1e-5 <= y-h/2 <= y+h/2 <= 1+1e-5):
            raise ValueError(f"{label}: caja inválida {line}")
    return len(lines)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("review", type=Path, nargs="+")
    args = parser.parse_args()
    reviews, sources = {}, {}
    for bundle in args.review:
        batch = json.loads((bundle / "review.json").read_text(encoding="utf-8"))
        overlap = reviews.keys() & batch.keys()
        if overlap:
            raise ValueError(f"Revisiones duplicadas: {overlap}")
        reviews.update(batch)
        sources.update(dict.fromkeys(batch, bundle))
    original = json.loads((ROOT / "outputs/dataset_v1/split_manifest.json").read_text())
    checked = {r["filename"] for r in original}
    occupied = {r["group"] for r in original}
    integrity = json.loads((ROOT / "outputs/dataset_v1_source/source_integrity.json").read_text())
    groups = {r["filename"]: r["group"] for r in integrity}
    links = json.loads((ROOT / "outputs/dataset_v1_source/similarity_links.json").read_text())
    forbidden = {b for a,b in links if a in checked} | {a for a,b in links if b in checked}
    target = OUT / "datasets/recovery_trainval"
    shutil.copytree(OUT / "datasets/expanded_trainval", target)
    added = []
    heldout = []
    for name, review in sorted(reviews.items()):
        if "boxes" not in review:
            continue
        if name in checked or name in forbidden or groups[name] in occupied:
            raise ValueError(f"Grupo compartido con datos originales: {name}")
        occupied.add(groups[name])
        src = ROOT / "dataset" / name
        label = sources[name] / "labels" / Path(name).with_suffix(".txt")
        count = validate_boxes(label)
        if count != review["boxes"]:
            raise ValueError(f"Recuento distinto de la revisión: {name}")
        split = "test" if name in RESERVED else "train"
        base = OUT / "datasets/difficult_test" if split == "test" else target
        for kind, file in (("images", src), ("labels", label)):
            dest = base / kind / split
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, dest / file.name)
        row = dict(filename=name, group=groups[name], split=split, sha256=sha(src),
                   label_sha256=sha(label), annotation="visual_manual", **review)
        (heldout if split == "test" else added).append(row)
    data = dict(path=str(target), train="images/train", val="images/val",
                names={0:"DAMM",1:"TURIA",2:"CACAOLAT"})
    (target/"data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    manifest = json.loads((target/"split_manifest.json").read_text())
    (target/"split_manifest.json").write_text(json.dumps(manifest+added, indent=2), encoding="utf-8")
    # Ultralytics requires train and val keys even when running validation on test.
    # This file lives apart from all training commands.
    test = OUT / "datasets/difficult_test"
    data.update(path=str(test), train=str(target/"images/train"),val=str(target/"images/val"),test="images/test")
    (test/"data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    (test/"split_manifest.json").write_text(json.dumps(heldout, indent=2), encoding="utf-8")
    audit = OUT / "audit"
    audit.mkdir(exist_ok=True)
    for bundle in args.review:
        shutil.copytree(bundle/"previews", audit/"manual_previews", dirs_exist_ok=True)
        shutil.copytree(bundle/"labels", audit/"manual_labels", dirs_exist_ok=True)
    (audit/"manual_review.json").write_text(json.dumps(reviews, indent=2), encoding="utf-8")
    print(f"Recuperadas para train: {len(added)}. Prueba difícil reservada: {len(heldout)}.")

if __name__ == "__main__":
    main()