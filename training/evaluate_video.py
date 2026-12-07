"""Evaluate actual YOLO + tracking + placement events without activating weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.detection import Detector
from app.orders import Order
from app.processing import Session
from evaluate_counting import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_source = parser.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--weights", type=Path)
    model_source.add_argument("--configured-model", action="store_true")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--roi",
        type=Path,
        required=True,
        help="JSON polygon, or a report containing roi",
    )
    parser.add_argument("--order", type=Path, default=ROOT / "examples/order.json")
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--tolerance", type=float, default=1.5)
    parser.add_argument("--source-group", default="unspecified")
    parser.add_argument("--require-exact", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Usa una carpeta nueva: no se sobrescriben resultados.")
    if args.require_exact and not args.truth:
        parser.error("require-exact necesita anotaciones temporales --truth.")
    roi_data = json.loads(args.roi.read_text(encoding="utf-8"))
    roi = roi_data["roi"] if isinstance(roi_data, dict) else roi_data
    order = Order.model_validate_json(args.order.read_text(encoding="utf-8"))
    # Reuse request validation; reading metadata never writes beside the source video.
    from app.main import StartRequest, counting_defaults
    from app.model_config import model_settings

    StartRequest(order=order, roi=roi)
    cap = cv2.VideoCapture(str(args.video))
    metadata = dict(
        fps=cap.get(cv2.CAP_PROP_FPS),
        total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(3)),
        height=int(cap.get(4)),
    )
    cap.release()
    if metadata["fps"] <= 0 or metadata["total_frames"] <= 0:
        parser.error("Vídeo no válido.")
    metadata["duration"] = metadata["total_frames"] / metadata["fps"]
    config = model_settings() if args.configured_model else dict(
        weights=args.weights.resolve(),
        path=str(args.weights),
        version="evaluation",
        imgsz=args.imgsz,
    )
    session = Session(
        args.output.name,
        order,
        "real",
        roi,
        counting_defaults(config) if args.configured_model else {},
        False,
        args.video,
        metadata,
        output_directory=args.output,
        detector_factory=lambda: Detector(config),
    )
    session.run()
    report = session.snapshot()
    report.pop("frame", None)
    metrics = (
        evaluate(
            json.loads(args.truth.read_text(encoding="utf-8")), report, args.tolerance
        )
        if args.truth
        else {}
    )
    metrics.update(
        result=report["result"],
        inventory=report["inventory"],
        error_alerts=report["error_alerts"],
        review_alerts=report["review_alerts"],
        video=str(args.video.resolve()),
        video_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),
        source_group=args.source_group,
        model=report["model"],
        processing_fps=report["processing_fps"],
        counting_policy=report["counting_policy"],
    )
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if report["status"] == "error":
        raise SystemExit(report["error"])
    if args.require_exact and (
        report["result"] != "Correcto"
        or metrics["total_absolute_count_error"]
        or metrics["missed_placements"]
        or metrics["missed_removals"]
        or metrics["extra_events"]
        or metrics["false_alerts"]
    ):
        raise SystemExit(
            "El candidato no supera la prueba de eventos; no se debe activar."
        )


if __name__ == "__main__":
    main()
