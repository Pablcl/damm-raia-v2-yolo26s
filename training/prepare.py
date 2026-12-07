"""Read-only audit of source images/labels, then grouped copy into a NEW directory.

Explicit empty .txt = reviewed negative. Missing .txt NEVER means negative.
groups.csv columns: filename,group. Use the same group for all derivatives/scenes.
Exact and perceptually near images are additionally merged before splitting.
"""

import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path
import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]


def audit(images, labels, manifest):
    paths = sorted(
        p for p in images.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not paths:
        raise ValueError("No hay imágenes.")
    groups = {}
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("group", "").strip() or row["filename"] in groups:
                raise ValueError("Cada imagen requiere un grupo único y no vacío.")
            groups[row["filename"]] = row["group"]
    records = []
    seen_stems = set()
    class_counts = [0, 0, 0]
    negatives = 0
    for path in paths:
        relative = path.relative_to(images).as_posix()
        if relative not in groups:
            raise ValueError(f"Falta grupo de origen: {relative}")
        if path.stem in seen_stems:
            raise ValueError(f"Nombre base duplicado: {path.stem}")
        seen_stems.add(path.stem)
        label = labels / path.relative_to(images).with_suffix(".txt")
        if not label.exists():
            raise ValueError(f"Falta anotación revisada: {label}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Imagen ilegible: {path}")
        text = label.read_text(encoding="utf-8").strip()
        if not text:
            negatives += 1
        for line in text.splitlines():
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Etiqueta inválida: {label}: {line}")
            cls = int(fields[0])
            x, y, w, h = map(float, fields[1:])
            if (
                str(cls) != fields[0]
                or cls not in (0, 1, 2)
                or not (
                    0 < w <= 1
                    and 0 < h <= 1
                    and 0 <= x - w / 2
                    and x + w / 2 <= 1.000001
                    and 0 <= y - h / 2
                    and y + h / 2 <= 1.000001
                )
            ):
                raise ValueError(f"Clase o caja fuera de rango: {label}: {line}")
            class_counts[cls] += 1
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 8))
        bits = (gray[:, 1:] > gray[:, :-1]).flatten()
        dhash = int("".join("1" if v else "0" for v in bits), 2)
        low = cv2.dct(
            cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (32, 32)).astype(
                "float32"
            )
        )[:8, :8].flatten()[1:]
        median = sorted(low)[len(low) // 2]
        phash = int("".join("1" if v > median else "0" for v in low), 2)
        records.append(
            dict(
                path=path,
                label=label,
                filename=relative,
                group=groups[relative],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                dhash=dhash,
                phash=phash,
                classes={int(line.split()[0]) for line in text.splitlines()},
            )
        )
    return records, dict(
        images=len(paths), negative_images=negatives, boxes_by_class=class_counts
    )


def prepare(images, labels, manifest, output, seed=42, previous_split=None):
    for source in (images, labels):
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError(
                "La salida debe estar fuera de los directorios originales de imágenes y etiquetas."
            )
    records, summary = audit(images, labels, manifest)
    if output.exists():
        raise ValueError(
            "La salida ya existe. Usa un directorio nuevo; no se sobrescribe."
        )
    parent = {r["group"]: r["group"] for r in records}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for i, a in enumerate(records):
        for b in records[:i]:
            if (
                a["sha256"] == b["sha256"]
                or (a["dhash"] ^ b["dhash"]).bit_count() <= 6
                or (a["phash"] ^ b["phash"]).bit_count() <= 8
            ):
                parent[find(a["group"])] = find(b["group"])
    grouped = {}
    for r in records:
        grouped.setdefault(find(r["group"]), []).append(r)
    keys = list(grouped)
    random.Random(seed).shuffle(keys)
    if len(keys) < 3:
        raise ValueError(
            "Se requieren al menos 3 grupos independientes después de reconciliar duplicados."
        )
    train_n = max(1, int(len(keys) * 0.7))
    val_n = max(1, int(len(keys) * 0.15))
    train_n = min(train_n, len(keys) - 2)
    val_n = min(val_n, len(keys) - train_n - 1)
    sets = {
        "train": keys[:train_n],
        "val": keys[train_n : train_n + val_n],
        "test": keys[train_n + val_n :],
    }
    if previous_split:
        previous = {
            r["filename"]: r["split"]
            for r in json.loads(Path(previous_split).read_text(encoding="utf-8"))
        }
        priority = {"train": 0, "val": 1, "test": 2}
        assigned = {
            key: split for split, group_keys in sets.items() for key in group_keys
        }
        for key, members in grouped.items():
            existing = [
                previous[r["filename"]] for r in members if r["filename"] in previous
            ]
            if existing:
                # A new derivative of a held-out scene is held out with its source.
                assigned[key] = max(existing, key=priority.get)
        sets = {
            split: [key for key in keys if assigned[key] == split]
            for split in ("train", "val", "test")
        }
    for split, split_keys in sets.items():
        classes = set().union(
            *(r["classes"] for key in split_keys for r in grouped[key])
        )
        if classes != {0, 1, 2}:
            raise ValueError(
                f"El split {split} no contiene las tres clases. Revisa grupos o semilla."
            )
    output.mkdir(parents=True)
    assignments = []
    for split, split_keys in sets.items():
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
        for key in split_keys:
            for r in grouped[key]:
                shutil.copy2(r["path"], output / "images" / split / r["path"].name)
                shutil.copy2(r["label"], output / "labels" / split / r["label"].name)
                assignments.append(
                    dict(
                        filename=r["filename"],
                        group=key,
                        split=split,
                        sha256=r["sha256"],
                        label_sha256=hashlib.sha256(
                            r["label"].read_bytes()
                        ).hexdigest(),
                    )
                )
    catalog = json.loads((ROOT / "backend/app/config/products.json").read_text())
    data = dict(
        path=str(output.resolve()),
        train="images/train",
        val="images/val",
        test="images/test",
        names={p["class_id"]: p["class_name"] for p in catalog},
    )
    (output / "data.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True), encoding="utf-8"
    )
    (output / "split_manifest.json").write_text(
        json.dumps(assignments, indent=2), encoding="utf-8"
    )
    (output / "audit.json").write_text(
        json.dumps(summary | {"independent_groups": len(keys)}, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--previous-split", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                prepare(
                    args.images,
                    args.labels,
                    args.groups,
                    args.output,
                    args.seed,
                    args.previous_split,
                )
                if args.output
                else audit(args.images, args.labels, args.groups)[1],
                indent=2,
            )
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"Auditoría detenida: {exc}\n")
