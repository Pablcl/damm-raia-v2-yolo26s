"""Paired confidence interval for the development-set mAP50–95 difference."""

import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from run_hard_scenes_pilot import DATA, FROZEN, PILOT

BASE = DATA / "trainval_yolo26s_targeted"
FIELDS = ("tp", "conf", "pred_cls", "target_cls")


def collect(weights, label):
    rows = {}
    model = YOLO(weights)

    def capture(validator):
        stats = validator.metrics.stats
        image_paths = list(validator.metrics.box.image_metrics)
        assert len(image_paths) == len(stats["tp"])
        for i in range(len(rows), len(image_paths)):
            rows[Path(image_paths[i]).name] = tuple(stats[key][i].copy() for key in FIELDS)

    model.add_callback("on_val_batch_end", capture)
    metrics = model.val(data=str(BASE / "data.yaml"), split="val", imgsz=416, batch=8,
                        workers=0, device="cpu", plots=False, verbose=False,
                        project=str(PILOT / "bootstrap-dev"), name=label, exist_ok=True)
    return rows, float(metrics.box.map)


def mean_ap(rows):
    stats = (np.concatenate(columns) for columns in zip(*rows))
    ap, classes = ap_per_class(*stats)[5:7]
    return float(ap.mean()) if len(classes) == 3 else None


def main():
    torch.set_num_threads(3)
    folder = PILOT / "evaluation"
    finalist = json.loads((folder / "followup-comparison.json").read_text())["chosen"]
    if finalist is None:
        print("No hay finalista para el remuestreo.")
        return
    names = {"frozen": FROZEN, "control": PILOT / "control/weights/best.pt",
             finalist: PILOT / finalist / "weights/best.pt"}
    manifest = json.loads((BASE / "split_manifest.json").read_text(encoding="utf-8"))
    groups = {}
    for row in manifest:
        if row["split"] == "val":
            groups.setdefault(row["group"], []).append(row["filename"])
    grouped = list(groups.values())
    whole_split = [file for group in grouped for file in group]
    stats = {}
    ap = {}
    for model, weights in names.items():
        rows, reported = collect(weights, model)
        assert sorted(rows) == sorted(whole_split)
        assert abs(mean_ap(list(rows.values())) - reported) < 1e-6
        stats[model], ap[model] = rows, reported

    deltas = {"frozen": [], "control": []}
    rng = np.random.default_rng(42)
    for _ in range(1_000):
        sampled = rng.integers(len(grouped), size=len(grouped))
        files = [file for position in sampled for file in grouped[position]]
        result = {name: mean_ap([rows[file] for file in files]) for name, rows in stats.items()}
        if any(value is None for value in result.values()):
            continue
        for name in deltas:
            deltas[name].append(result[finalist] - result[name])
    report = dict(finalist=finalist, groups=len(groups), point_estimates=ap,
                  comparisons={name: dict(
                      delta=ap[finalist] - ap[name], bootstrap_draws=len(values),
                      interval_95=np.quantile(values, [0.025, 0.975]).tolist(),
                  ) for name, values in deltas.items()})
    (folder / "bootstrap.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
