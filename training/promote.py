"""Activate only a completed, independently evaluated, catalog-compatible checkpoint."""

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def promote(weights, version, evaluation, dataset, review=None):
    if not re.fullmatch(r"v[1-9][0-9]*", version):
        raise ValueError("Versión esperada: v1, v2, ...")
    scores = json.loads(Path(evaluation).read_text(encoding="utf-8"))
    digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
    if scores.get("split") != "test" or scores.get("weights_sha256") != digest:
        raise ValueError(
            "Se requiere una evaluación test de estos mismos pesos, comprobada por SHA-256."
        )
    model = YOLO(str(weights))
    catalog = json.loads((ROOT / "backend/app/config/products.json").read_text())
    expected = {p["class_id"]: p["class_name"] for p in catalog}
    if model.task != "detect" or model.names != expected:
        raise ValueError("Modelo incompatible con el catálogo.")
    directory = ROOT / "models"
    directory.mkdir(exist_ok=True)
    destination = directory / f"best_{version}.pt"
    if (
        destination.exists()
        and hashlib.sha256(destination.read_bytes()).hexdigest() != digest
    ):
        raise ValueError("La versión ya existe con otros pesos. Usa una versión nueva.")
    if not destination.exists():
        shutil.copy2(weights, destination)
    manifest = json.loads(
        (Path(dataset) / "split_manifest.json").read_text(encoding="utf-8")
    )
    reviews = json.loads(Path(review).read_text(encoding="utf-8")) if review else []
    metadata = dict(
        version=version,
        weights=destination.name,
        sha256=digest,
        classes=model.names,
        activated_at=datetime.now(timezone.utc).isoformat(),
        imgsz=scores.get("imgsz", 512),
        evaluation=scores,
        dataset=str(Path(dataset).resolve()),
        split_counts={
            s: sum(r["split"] == s for r in manifest) for s in ("train", "val", "test")
        },
        approved_images=sum(r["status"] == "accepted" for r in reviews),
        pending_review=sum(r["status"] != "accepted" for r in reviews),
        limitations=[
            "Dataset sintético, sin validación industrial con vídeos reales.",
            "Anotaciones revisadas por agente visual; no constituyen auditoría humana independiente.",
            "Las imágenes pendientes de revisión no se han utilizado.",
            "El test de v1 no contiene palés vacíos; la evaluación de falsos positivos en negativos reales sigue pendiente.",
            "No se ha medido todavía la precisión del conteo sobre vídeos reales con verdad de referencia.",
        ],
    )
    (directory / f"best_{version}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    active = directory / "active.json"
    if active.exists():
        history = directory / "history"
        history.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        shutil.copy2(active, history / f"active-{stamp}.json")
    temp = directory / "active.json.tmp"
    temp.write_text(
        json.dumps(
            dict(
                weights=destination.name,
                version=version,
                imgsz=metadata["imgsz"],
                metadata=f"best_{version}.json",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    temp.replace(active)
    return metadata


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--review", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            promote(a.weights, a.version, a.evaluation, a.dataset, a.review),
            ensure_ascii=False,
            indent=2,
        )
    )
