"""Immutable evaluation archive and training registry. Read-only from the API."""

from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
from collections import Counter
import yaml
from .orders import ROOT


def read_index(root=ROOT):
    path = Path(root) / "models/metrics/index.json"
    return (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else dict(schema_version=1, trainings=[], evaluations=[], latest_id=None)
    )


def write_index(index, root=ROOT):
    directory = Path(root) / "models/metrics"
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "index.json.tmp"
    temporary.write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(directory / "index.json")


def record_training(run_directory, root=ROOT, **overrides):
    run = Path(run_directory)
    if not run.is_absolute():
        run = Path(root) / run
    weights = run / "weights/best.pt"
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    index = read_index(root)
    known = next((t for t in index["trainings"] if t["weights_sha256"] == digest), None)
    if known:
        return known["id"]
    args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((run / "results.csv").open(encoding="utf-8")))
    data = Path(args["data"])
    if not data.is_absolute():
        data = Path(root) / data
    manifest = json.loads(
        (data.parent / "split_manifest.json").read_text(encoding="utf-8")
    )
    splits = Counter(r["split"] for r in manifest)
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"])) if rows else {}
    item = dict(
        id="train_" + digest[:16],
        title=run.name,
        version=run.name,
        trained_at=datetime.now(timezone.utc).isoformat(),
        date_note="Finalización del entrenamiento registrada automáticamente.",
        base=str(args["model"]),
        epochs_completed=len(rows),
        epochs_requested=args["epochs"],
        best_epoch=int(best["epoch"]) if best else None,
        imgsz=args["imgsz"],
        batch=args["batch"],
        optimizer=args["optimizer"],
        learning_rate=args["lr0"],
        seed=args.get("seed"),
        device=args.get("device"),
        split_counts=dict(splits),
        approved_images=len(manifest),
        weights_sha256=digest,
        run=str(run.relative_to(root).as_posix()),
        status="candidate",
        status_note="Evaluación y activación pendientes.",
    )
    item.update(overrides)
    index["trainings"].append(item)
    write_index(index, root)
    return item["id"]


def archive_evaluation(report, root=ROOT, publish=False, **metadata):
    index = read_index(root)
    item = dict(report)
    item.pop("evaluation_id", None)
    item.update(metadata)
    if not item.get("training_id"):
        training = next(
            (
                t
                for t in index["trainings"]
                if t["weights_sha256"] == item["model"].get("sha256")
            ),
            None,
        )
        item["training_id"] = training["id"] if training else None
    item.setdefault("title", "Test de la configuración de la aplicación")
    item.setdefault("kind", "runtime_test")
    identity = hashlib.sha256(
        json.dumps(item, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    evaluation_id = "eval_" + identity
    item["evaluation_id"] = evaluation_id
    directory = Path(root) / "models/metrics/history"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{evaluation_id}.json"
    encoded = json.dumps(item, indent=2, ensure_ascii=False)
    if not path.exists():
        path.write_text(encoded, encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != item:
        raise ValueError("No se sobrescribe una evaluación histórica.")
    m = item["images"]
    summary = dict(
        id=evaluation_id,
        title=item["title"],
        kind=item["kind"],
        evaluated_at=item["evaluated_at"],
        date_note=item.get("date_note"),
        model_version=item["model"]["version"],
        training_id=item["training_id"],
        image_count=m["image_count"],
        precision=m["precision"],
        recall=m["recall"],
        f1=m["f1"],
        map50=m.get("map50"),
        map50_95=m.get("map50_95"),
        protocol=item.get("protocol", "runtime_0.1"),
    )
    if not any(e["id"] == evaluation_id for e in index["evaluations"]):
        index["evaluations"].append(summary)
    if publish:
        temporary = Path(root) / "models/metrics/latest.json.tmp"
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(temporary.with_name("latest.json"))
        index["latest_id"] = evaluation_id
    write_index(index, root)
    return evaluation_id


def report_path(root=ROOT, evaluation_id=None):
    directory = Path(root) / "models/metrics"
    if evaluation_id is None:
        return directory / "latest.json"
    if not re.fullmatch(r"eval_[0-9a-f]{16}", evaluation_id):
        raise ValueError("Evaluación no encontrada.")
    index = read_index(root)
    if not any(e["id"] == evaluation_id for e in index["evaluations"]):
        raise ValueError("Evaluación no encontrada.")
    return directory / "history" / f"{evaluation_id}.json"
