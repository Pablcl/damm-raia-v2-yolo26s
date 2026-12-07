"""Explicit training command; never invoked by application startup."""

import argparse
import json
from pathlib import Path
import yaml
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="outputs/training")
    parser.add_argument("--name", default="damm")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--mosaic", type=float, default=0.7)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--hsv-s", type=float, default=0.7)
    parser.add_argument("--hsv-v", type=float, default=0.4)
    parser.add_argument("--translate", type=float, default=0.1)
    parser.add_argument("--scale", type=float, default=0.5)
    args = parser.parse_args()
    if not (args.data.parent / "split_manifest.json").is_file():
        parser.error("Ejecuta primero prepare.py sobre anotaciones revisadas.")
    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    expected = {
        p["class_id"]: p["class_name"]
        for p in json.loads(
            (
                Path(__file__).resolve().parents[1] / "backend/app/config/products.json"
            ).read_text()
        )
    }
    if config.get("names") != expected:
        parser.error("Las clases no coinciden con el catálogo.")
    model = YOLO(args.base)
    torch.set_num_threads(args.threads)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
        batch=args.batch,
        workers=0,
        cache=False if args.no_cache else "ram",
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        degrees=10,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        freeze=args.freeze,
        warmup_epochs=args.warmup_epochs,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        translate=args.translate,
        scale=args.scale,
        amp=False,
        seed=args.seed,
        deterministic=True,
        exist_ok=False,
    )
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
    from app.metrics_history import record_training

    record_training(Path(model.trainer.save_dir))
    print("Evalúa best.pt con evaluate.py antes de copiarlo a models/best.pt.")


if __name__ == "__main__":
    main()
