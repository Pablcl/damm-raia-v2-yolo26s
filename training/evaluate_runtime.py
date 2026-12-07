"""Evaluate the configured detector on images and optionally archive video diagnostics."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.detection import Detector
from app.evaluation_config import pipeline_fingerprint
from app.model_config import model_settings
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou


def rates(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return dict(
        tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "outputs/dataset_v1/data.yaml"
    )
    parser.add_argument("--video-checks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Usa una carpeta nueva.")
    args.output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    fingerprint = pipeline_fingerprint()
    settings = model_settings()
    detector = Detector(settings)
    confidence = detector.minimum_confidence
    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    dataset = Path(cfg["path"])
    names = detector.model.names
    counts = {k: Counter(tp=0, fp=0, fn=0) for k in names}
    all_tp = []
    all_conf = []
    all_pred = []
    all_truth = []
    per_image = []
    negatives = 0
    matcher = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    dataset_digest = hashlib.sha256()
    for path in sorted((dataset / cfg["test"]).iterdir()):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        label = dataset / "labels/test" / path.with_suffix(".txt").name
        dataset_digest.update(path.name.encode())
        dataset_digest.update(path.read_bytes())
        dataset_digest.update(label.read_bytes())
        truth = torch.tensor(
            [list(map(float, line.split())) for line in label.read_text().splitlines()],
            dtype=torch.float32,
        ).reshape(-1, 5)
        xywh = truth[:, 1:]
        gt_boxes = torch.cat(
            (xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), 1
        )
        if not len(truth):
            negatives += 1
        frame = cv2.imread(str(path))
        # Same detector callback, input floor and NMS as application, without video tracking.
        result = detector.model.predict(
            frame,
            imgsz=detector.imgsz,
            **detector.inference_options,
            device=detector.device,
            verbose=False,
        )[0]
        order = torch.argsort(result.boxes.conf, descending=True)
        conf = result.boxes.conf[order].cpu()
        classes = result.boxes.cls[order].cpu()
        boxes = result.boxes.xyxyn[order].cpu()
        correct = BaseValidator.match_predictions(
            matcher, classes, truth[:, 0], box_iou(gt_boxes, boxes)
        )
        all_tp.append(correct.numpy())
        all_conf.append(conf.numpy())
        all_pred.append(classes.numpy())
        all_truth.append(truth[:, 0].numpy())
        accepted = conf >= confidence
        for cls in names:
            target = int((truth[:, 0] == cls).sum())
            tp = int((correct[:, 0] & accepted & (classes == cls)).sum())
            predicted = int((accepted & (classes == cls)).sum())
            counts[cls].update(tp=tp, fp=predicted - tp, fn=target - tp)
        per_image.append(
            dict(
                filename=path.name,
                expected=len(truth),
                predicted=int(accepted.sum()),
                matched=int((correct[:, 0] & accepted).sum()),
            )
        )
    ap = ap_per_class(
        np.concatenate(all_tp),
        np.concatenate(all_conf),
        np.concatenate(all_pred),
        np.concatenate(all_truth),
        plot=False,
    )[5]
    total = Counter()
    for row in counts.values():
        total.update(row)
    image_metrics = dict(
        rates(**dict(total)),
        map50=float(ap[:, 0].mean()),
        map50_95=float(ap.mean()),
        image_count=len(per_image),
        box_count=sum(x["expected"] for x in per_image),
        negative_images=negatives,
        confidence=confidence,
        iou_match=0.5,
        ap_min_confidence=detector.inference_options["conf"],
        ap_note="AP calculada desde la confianza mínima del detector, antes de ByteTrack. El punto fijo usa el umbral del contador.",
        per_class=[
            dict(name=names[k], **rates(**dict(v)), expected=v["tp"] + v["fn"])
            for k, v in counts.items()
        ],
        per_image=per_image,
        dataset_sha256=dataset_digest.hexdigest(),
        split="test",
        domain="synthetic",
    )
    videos = []
    if args.video_checks:
        checks = json.loads(args.video_checks.read_text(encoding="utf-8"))
        for index, check in enumerate(checks):
            output = args.output / f"video_{index:02d}"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "training/evaluate_video.py"),
                    "--configured-model",
                    "--video",
                    check["video"],
                    "--roi",
                    check["roi"],
                    "--truth",
                    check["truth"],
                    "--order",
                    check.get("order", "examples/order.json"),
                    "--source-group",
                    check["source_group"],
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            scores = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            videos.append(dict(filename=Path(check["video"]).name, **scores))
    active = model_settings()
    if (
        hashlib.sha256(active["weights"].read_bytes()).hexdigest()
        != detector.info["sha256"]
        or active != settings
    ):
        raise RuntimeError("Cambió el modelo activo durante el test; no se publica.")
    if fingerprint != pipeline_fingerprint():
        raise RuntimeError("Cambió la configuración durante el test; no se publica.")
    report = dict(
        schema_version=1,
        started_at=started,
        evaluated_at=datetime.now(timezone.utc).isoformat(),
        model=detector.info,
        pipeline_fingerprint=fingerprint,
        images=image_metrics,
        videos=videos,
        video_scene_count=len({v["source_group"] for v in videos}),
        limitations=[
            "Test pequeño de 25 imágenes sintéticas, ya consultado en ajustes anteriores; no es una nueva prueba ciega.",
            "El test no contiene palés vacíos ni negativos para medir falsas alarmas en ellos.",
            "Las etiquetas fueron revisadas por agente visual, sin auditoría humana independiente.",
            "Las métricas de imágenes evalúan la detección; los eventos de vídeo evalúan seguimiento y conteo.",
        ],
        artifact=str(args.output.relative_to(ROOT).as_posix())
        if args.output.is_relative_to(ROOT)
        else str(args.output),
    )
    if videos:
        report["limitations"].append("Referencia temporal aproximada, tolerancia de emparejamiento 1,5 s.")
    path = args.output / "metrics.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.publish:
        from app.metrics_history import archive_evaluation

        archive_evaluation(report, publish=True)
    print(
        json.dumps(
            dict(
                image_metrics={
                    k: v
                    for k, v in image_metrics.items()
                    if k not in ("per_image", "per_class")
                },
                videos=[
                    dict(
                        filename=v["filename"],
                        result=v["result"],
                        matched=v["matched_events"],
                        extra=v["extra_events"],
                    )
                    for v in videos
                ],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
