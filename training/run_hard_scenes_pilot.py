"""Compare frozen YOLO26s and matched fine-tuning runs on grouped data."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/v2/datasets"
PILOT = ROOT / "outputs/v2/experiments/hard-scenes-pilot"
FROZEN = ROOT / "models/candidates/yolo26s-campaign.pt"
FLOW = ROOT / "outputs/v2/flow-new"
AUDIT = ROOT / "outputs/v2/audit/yolo26s-targeted"
TRACKING_ERRORS = ("missed_placements", "missed_removals", "extra_events", "total_absolute_count_error")
KNOWN_CLIPS = ("historical", "historical-first", "retirada", "ocultacion", "turia-unica",
               "turia-apiladas")
DEV_CLIPS = ("empty", "occlusion", "removal", "stack")
FOLLOWUP_DATA = {
    "originals-only": "trainval_yolo26s_hard_originals",
    "dense-mixed": "trainval_yolo26s_hard_dense",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(ROOT / "training" / script), *map(str, args)],
                   cwd=ROOT, check=True)


def train_candidate(name, dataset, seed=42):
    weights = PILOT / name / "weights/best.pt"
    if not weights.is_file():
        run("train.py", "--data", DATA / dataset / "data.yaml",
            "--base", FROZEN, "--device", "cpu", "--epochs", 12, "--batch", 3, "--imgsz", 416,
            "--threads", 3, "--patience", 4, "--seed", seed, "--lr0", 0.00008, "--freeze", 10,
            "--warmup-epochs", 0, "--mosaic", 0, "--close-mosaic", 0, "--hsv-s", 0.35,
            "--hsv-v", 0.25, "--translate", 0.05, "--scale", 0.2, "--no-cache",
            "--project", PILOT, "--name", name)
    return weights


def evaluate(label, weights, *, development_only=False):
    output = PILOT / "evaluation" / label
    for name, dataset, split in (
        ("validation", "trainval_yolo26s_targeted", "val"),
        ("original", "comparison_original", "test"),
        ("difficult", "difficult_test", "test"),
    ):
        if development_only and split != "val":
            continue
        dest = output / name
        if not (dest / "metrics.json").is_file():
            run("evaluate.py", "--weights", weights, "--data", DATA / dataset / "data.yaml",
                "--split", split, "--imgsz", 416, "--output", dest)

    video_inputs = PILOT / "video-inputs"
    video_inputs.mkdir(exist_ok=True, parents=True)
    historical = read(AUDIT / "tercer-clip-truth.json")
    cases = {"historical": (ROOT / historical["source"], AUDIT / "tercer-clip-roi.json",
                            AUDIT / "tercer-clip-truth.json"),
             "historical-first": (
                 ROOT / "outputs/v2/system/Worker_loading_crates_onto_pallet_1103f431.mp4",
                 ROOT / "outputs/2d10e1bc97454abfb21e1fcd9af30fa5/report.json",
                 ROOT / "outputs/refinement_v2/placement_truth.json",
             )}
    times = {"retirada": 4.0, "turia-unica": 3.2, "turia-apiladas": 3.15}
    for name, ref in read(FLOW / "referencias.json").items():
        events = [dict(kind="placed", sku=sku, time=0)
                  for sku, count in ref["initial"].items() for _ in range(count)]
        events.extend(dict(kind=kind, sku=sku, time=times[name]) for kind, sku in ref["actions"])
        inputs = video_inputs / f"{name}.json"
        inputs.write_text(json.dumps(dict(roi=ref["roi"], events=events,
                                          inventory=expected_inventory(events))),
                          encoding="utf-8")
        cases[name] = (FLOW / f"{name}.mp4", inputs, inputs)
    if development_only:
        cases.clear()
    for path in (PILOT / "sequences").glob("*.json"):
        cases[path.stem] = (path.with_suffix(".mp4"), path, path)
    for name, (video, roi, truth) in cases.items():
        dest = output / "videos" / f"{name}.json"
        if not dest.is_file():
            run("benchmark_v2.py", "--weights", weights, "--video", video, "--roi", roi,
                "--truth", truth, "--imgsz", 416, "--confidence", 0.25, "--single-scale",
                "--output", dest)


def expected_inventory(events):
    inventory = {}
    for event in events:
        sku = event["sku"]
        inventory[sku] = inventory.get(sku, 0) + (1 if event["kind"] == "placed" else -1)
    return {sku: count for sku, count in inventory.items() if count}


def compare():
    root = PILOT / "evaluation"
    models = {}
    for name in ("frozen", "control", "augmented"):
        folder = root / name
        models[name] = dict(
            detector={split: read(folder / split / "metrics.json")
                      for split in ("validation", "original", "difficult")},
            video={path.stem: read(path) for path in (folder / "videos").glob("*.json")},
        )
    frozen, control, candidate = [models[name] for name in ("frozen", "control", "augmented")]
    validation = candidate["detector"]["validation"]["map50_95"]
    better_ap = all(validation > model["detector"]["validation"]["map50_95"]
                    for model in (frozen, control))
    recall_regressions, video_regressions = diagnostic_regressions(frozen, candidate)
    report = dict(models=models, validation_beats_both=better_ap,
                  recall_regressions=recall_regressions, video_regressions=video_regressions,
                  retain_candidate=better_ap and not recall_regressions and not video_regressions,
                  verified_on_real_camera=False)
    (root / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_summary(root, report)
    print({k: v for k, v in report.items() if k != "models"}, flush=True)


def event_regressions(reference, evaluation, clips):
    return [
        [case, metric] for case in clips for metric in TRACKING_ERRORS
        if evaluation[case]["event_metrics"][metric] > reference[case]["event_metrics"][metric]
    ]


def diagnostic_regressions(reference, evaluation):
    recalls = []
    for split in ("original", "difficult"):
        old = reference["detector"][split]["fixed_operating_point"]["per_class"]
        new = evaluation["detector"][split]["fixed_operating_point"]["per_class"]
        recalls.extend([split, sku] for sku in old if new[sku]["recall"] < old[sku]["recall"])
    return recalls, event_regressions(reference["video"], evaluation["video"], KNOWN_CLIPS)


def select_development_finalist():
    root = PILOT / "evaluation"
    primary = read(root / "comparison.json")["models"]
    threshold = max(m["detector"]["validation"]["map50_95"] for m in primary.values())
    baseline = primary["frozen"]
    followups = {}
    for name in FOLLOWUP_DATA:
        folder = root / name
        ap = read(folder / "validation/metrics.json")["map50_95"]
        videos = {case: read(folder / "videos" / f"{case}.json") for case in DEV_CLIPS}
        regressions = event_regressions(baseline["video"], videos, DEV_CLIPS)
        followups[name] = dict(map50_95=ap, video_regressions=regressions,
                               eligible=ap > threshold and not regressions)
    eligible = [name for name, result in followups.items() if result["eligible"]]
    chosen = max(eligible, key=lambda name: followups[name]["map50_95"], default=None)
    report = dict(comparison_threshold=threshold, development=followups, chosen=chosen,
                  verified_on_real_camera=False)
    destination = root / "followup-comparison.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if chosen:
        evaluate(chosen, PILOT / chosen / "weights/best.pt")
        folder = root / chosen
        result = dict(detector={split: read(folder / split / "metrics.json")
                                for split in ("original", "difficult")},
                      video={case: read(folder / "videos" / f"{case}.json") for case in KNOWN_CLIPS})
        recall, video = diagnostic_regressions(baseline, result)
        report.update(recall_regressions=recall, video_regressions=video,
                      retain_candidate=not recall and not video)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


def replicate_finalist():
    root = PILOT / "evaluation"
    selection = read(root / "followup-comparison.json")
    finalist = selection["chosen"]
    if not finalist:
        print("Ninguna ampliación adicional superó el criterio de desarrollo.", flush=True)
        return
    names = {"control": "trainval_yolo26s_targeted", finalist: FOLLOWUP_DATA[finalist]}
    results = {}
    for name, dataset in names.items():
        label = f"{name}-seed1337"
        weights = train_candidate(label, dataset, seed=1337)
        evaluate(label, weights, development_only=True)
        folder = root / label
        ap = read(folder / "validation/metrics.json")["map50_95"]
        clips = {name: read(folder / "videos" / f"{name}.json")["event_metrics"] for name in DEV_CLIPS}
        results[name] = dict(map50_95=ap, development_videos=clips)
    delta = results[finalist]["map50_95"] - results["control"]["map50_95"]
    report = dict(seed=1337, finalist=finalist, results=results, delta_map50_95=delta)
    (root / "replication.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({"seed": 1337, "finalist": finalist, "delta_map50_95": delta}, flush=True)


def write_summary(root, report):
    models = report["models"]
    lines = [
        "# Piloto de escenas difíciles YOLO26s", "",
        "Los dos reentrenamientos parten del mismo YOLO26s, con semilla 42 y 416 px.",
        "La validación es idéntica en ambas ramas. La ampliación aporta 12 escenas y 60 imágenes.",
        "Los vídeos nuevos se construyeron por composición de imágenes. Son pruebas sintéticas.",
        "", "## Detección", "",
        "| Modelo | Conjunto | mAP50–95 | Precisión y recall de Ultralytics | Recall operativo DAMM / TURIA / CACAOLAT |",
        "|---|---|---:|---|---|",
    ]
    for model, result in models.items():
        for split, m in result["detector"].items():
            per_class = m["fixed_operating_point"]["per_class"]
            recall = " / ".join(f"{per_class[sku]['recall']:.3f}" for sku in ("DAMM", "TURIA", "CACAOLAT"))
            lines.append(f"| {model} | {split} | {m['map50_95']:.3f} | {m['precision']:.3f} / "
                         f"{m['recall']:.3f} | {recall} |")
    lines += [
        "", "El recall operativo de imagen usa confianza 0,50 e IoU de emparejamiento 0,50.",
        "", "## Verificación de pedidos", "",
        "Una escala, 416 px y umbral del contador 0,25 para los tres modelos.",
        "", "| Modelo | Clip | Eventos correctos | Colocaciones omitidas | Retiradas omitidas |"
        " Eventos extra | Error de inventario | FPS |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, result in models.items():
        for clip, recording in result["video"].items():
            m = recording["event_metrics"]
            lines.append(f"| {model} | {clip} | {m['matched_events']} | {m['missed_placements']} | "
                         f"{m['missed_removals']} | {m['extra_events']} | "
                         f"{m['total_absolute_count_error']} | {recording['fps']:.2f} |")
    lines += [
        "", "## Diagnóstico por escena compuesta", "",
        "Muestreo a 2 Hz. TP, FP y FN se calculan a confianza 0,25 e IoU 0,50.",
        "Un cambio de ID se mide entre observaciones válidas de una misma caja de referencia.",
        "", "| Modelo | Escena | Producto | Detector TP / FP / FN | ByteTrack TP / FP / FN | Cambios de ID |",
        "|---|---|---|---|---|---:|",
    ]
    for model, result in models.items():
        for clip, recording in result["video"].items():
            sampled = recording.get("sampled_frame_diagnostics", [])
            detector, tracker = {}, {}
            for frame in sampled:
                for stage, accum in (("detector", detector), ("tracker", tracker)):
                    for sku, counts in frame[stage].items():
                        accum.setdefault(sku, Counter()).update(counts)
            for sku in sorted(detector.keys() | tracker.keys()):
                a, b = detector.get(sku, Counter()), tracker.get(sku, Counter())
                lines.append(f"| {model} | {clip} | {sku} | {a['tp']} / {a['fp']} / {a['fn']} | "
                             f"{b['tp']} / {b['fp']} / {b['fn']} | {b['id_changes']} |")
    lines += [
        "", "## Decisión", "",
        f"- Supera a los dos controles en mAP50–95 de validación **{report['validation_beats_both']}**.",
        f"- Retrocesos de recall por producto en reserva **{report['recall_regressions']}**.",
        f"- Retrocesos de eventos o inventario en vídeos conocidos **{report['video_regressions']}**.",
        f"- Cumple los criterios para conservarlo como candidato **{report['retain_candidate']}**.",
        "- La activación requiere una evaluación independiente con vídeo de cámara real.",
    ]
    (root / "informe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frozen-only", action="store_true")
    mode.add_argument("--originals-ablation", action="store_true")
    mode.add_argument("--dense-followup", action="store_true")
    mode.add_argument("--select-finalist", action="store_true")
    mode.add_argument("--replicate-finalist", action="store_true")
    args = parser.parse_args()
    if args.frozen_only:
        evaluate("frozen", FROZEN)
        return
    if args.select_finalist:
        select_development_finalist()
        return
    if args.replicate_finalist:
        replicate_finalist()
        return
    if args.originals_ablation or args.dense_followup:
        name = "dense-mixed" if args.dense_followup else "originals-only"
        weights = train_candidate(name, FOLLOWUP_DATA[name])
        evaluate(name, weights, development_only=True)
        return
    control = PILOT / "control/weights/best.pt"
    if not control.is_file():
        parser.error(f"Falta completar el control: {control}")
    evaluate("frozen", FROZEN)
    evaluate("control", control)
    evaluate("augmented", train_candidate("augmented", "trainval_yolo26s_hard_scenes"))
    compare()


if __name__ == "__main__":
    main()
