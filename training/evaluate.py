import argparse
import json
import hashlib
from pathlib import Path
from ultralytics import YOLO
import torch
import yaml
from collections import Counter


def fixed_threshold_metrics(model, data_path, split, imgsz, device, save_dir):
    config = yaml.safe_load(Path(data_path).read_text(encoding="utf-8"))
    dataset = Path(config["path"])
    folder = dataset / config[split]
    total = {c: Counter(tp=0, fp=0, fn=0) for c in model.names}
    per_image = []
    timings = []
    for index, path in enumerate(sorted(folder.glob("*"))):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        labels = dataset / "labels" / split / path.with_suffix(".txt").name
        truth = []
        for line in labels.read_text().splitlines():
            c, x, y, w, h = map(float, line.split())
            truth.append((int(c), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
        result = model.predict(
            str(path), imgsz=imgsz, conf=0.5, iou=0.7, device=device, verbose=False
        )[0]
        timings.append(result.speed["inference"])
        used = set()
        for box in sorted(result.boxes, key=lambda b: -float(b.conf.item())):
            cls = int(box.cls.item())
            pred = box.xyxyn[0].tolist()
            candidates = []
            for j, (target, gt) in enumerate(truth):
                if j in used or target != cls:
                    continue
                area = max(0, min(pred[2], gt[2]) - max(pred[0], gt[0])) * max(
                    0, min(pred[3], gt[3]) - max(pred[1], gt[1])
                )
                union = (
                    (pred[2] - pred[0]) * (pred[3] - pred[1])
                    + (gt[2] - gt[0]) * (gt[3] - gt[1])
                    - area
                )
                candidates.append((area / max(union, 1e-9), j))
            if candidates and max(candidates)[0] >= 0.5:
                _, j = max(candidates)
                used.add(j)
                total[cls]["tp"] += 1
            else:
                total[cls]["fp"] += 1
        for j, (cls, _) in enumerate(truth):
            if j not in used:
                total[cls]["fn"] += 1
        per_image.append(
            dict(
                filename=path.name,
                expected_boxes=len(truth),
                predicted_boxes=len(result.boxes),
                matched_boxes=len(used),
            )
        )
        if index < 6:
            result.save(str(save_dir / f"test_prediction_{index:02d}.jpg"))
    counts = Counter()
    by_class = {}
    for cls, c in total.items():
        counts.update(c)
        precision = c["tp"] / max(c["tp"] + c["fp"], 1)
        recall = c["tp"] / max(c["tp"] + c["fn"], 1)
        by_class[model.names[cls]] = dict(c) | dict(
            precision=precision,
            recall=recall,
            f1=2 * precision * recall / max(precision + recall, 1e-9),
        )
    precision = counts["tp"] / max(counts["tp"] + counts["fp"], 1)
    recall = counts["tp"] / max(counts["tp"] + counts["fn"], 1)
    return dict(
        confidence=0.5,
        iou_match=0.5,
        precision_micro=precision,
        recall_micro=recall,
        f1_micro=2 * precision * recall / max(precision + recall, 1e-9),
        counts=dict(counts),
        per_class=by_class,
        per_image=per_image,
        mean_inference_ms=sum(timings) / max(len(timings), 1),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.output.exists():
        p.error("Usa una carpeta de resultados nueva.")
    model = YOLO(args.weights)
    torch.set_num_threads(6)
    metrics = model.val(
        data=args.data,
        split=args.split,
        plots=True,
        project=str(args.output.parent.resolve()),
        name=args.output.name,
        exist_ok=False,
        imgsz=args.imgsz,
        device=args.device,
        batch=8,
        workers=0,
    )
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    result = dict(
        precision=precision,
        recall=recall,
        f1_from_mean_precision_recall=2
        * precision
        * recall
        / max(precision + recall, 1e-9),
        f1_per_class=metrics.box.f1.tolist(),
        map50=float(metrics.box.map50),
        map50_95=float(metrics.box.map),
        low_threshold_confusion_matrix=metrics.confusion_matrix.matrix.tolist(),
        low_threshold_confidence=0.001,
        confusion_matrix_note="Matriz del barrido AP a confianza 0.001; para uso operativo consultar fixed_operating_point (confianza 0.5). Filas predicción, columnas referencia; última clase fondo.",
        weights=args.weights,
        data=args.data,
        split=args.split,
        weights_sha256=hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
        imgsz=args.imgsz,
        domain="synthetic",
    )
    result["fixed_operating_point"] = fixed_threshold_metrics(
        model, args.data, args.split, args.imgsz, args.device, Path(metrics.save_dir)
    )
    (Path(metrics.save_dir) / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
