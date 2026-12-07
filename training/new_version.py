"""Create a new approval manifest and label workspace without altering v1 or images."""

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("version")
    p.add_argument("--from-version", default="v1")
    a = p.parse_args()
    if not re.fullmatch(r"v[1-9][0-9]*", a.version) or not re.fullmatch(
        r"v[1-9][0-9]*", a.from_version
    ):
        p.error("Usa v1, v2, ...")
    output = ROOT / "annotations" / a.version
    if output.exists():
        p.error("La versión ya existe.")
    previous = ROOT / "annotations" / a.from_version
    prior = {}
    if (previous / "approval.csv").exists():
        with (previous / "approval.csv").open(encoding="utf-8-sig", newline="") as f:
            prior = {r["filename"]: r for r in csv.DictReader(f)}
    labels = output / "labels"
    labels.mkdir(parents=True)
    rows = []
    for image in sorted(
        p
        for p in (ROOT / "dataset").iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    ):
        row = prior.get(
            image.name,
            dict(
                filename=image.name,
                review_status="needs_review",
                source_group="",
                negative="false",
                note="Imagen nueva: etiquetar, revisar y asignar grupo de origen.",
            ),
        )
        source = previous / "labels" / image.with_suffix(".txt").name
        if source.exists():
            shutil.copy2(source, labels / source.name)
        rows.append(row)
    with (output / "approval.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "review_status",
                "source_group",
                "negative",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(output / "approval.csv")


if __name__ == "__main__":
    main()
