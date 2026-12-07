"""Replay the same synthetic actions under fixed, reproducible camera degradations."""

import json

import cv2
import numpy as np

from evaluate_hard_scene_robustness import degrade
from run_hard_scenes_pilot import FROZEN, PILOT, TRACKING_ERRORS, read, run


def render(source, dest, mode):
    cap = cv2.VideoCapture(str(source))
    assert cap.isOpened(), source
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened(), dest
    rng = np.random.default_rng(42)
    frames = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            image = degrade(image, mode, rng)
            if mode == "underexposure":
                dim = 0.81 + 0.19 * np.cos(frames / fps * np.pi / 4) ** 2
                image = cv2.convertScaleAbs(image, alpha=dim)
            writer.write(image)
            frames += 1
    finally:
        writer.release()
        cap.release()
    assert frames == round(8 * fps), source


def main():
    root = PILOT / "temporal-robustness"
    videos = root / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    finalist = read(PILOT / "evaluation/followup-comparison.json")["chosen"]
    if not finalist:
        print("No hay finalista para comparar en vídeo degradado.")
        return
    models = {"frozen": FROZEN, finalist: PILOT / finalist / "weights/best.pt"}
    report = {}
    for mode in ("underexposure", "low_resolution"):
        for source in sorted((PILOT / "sequences").glob("*.mp4")):
            case = f"{mode}-{source.stem}"
            dest_video = videos / f"{case}.mp4"
            truth = source.with_suffix(".json")
            if not dest_video.is_file():
                render(source, dest_video, mode)
            report[case] = {}
            for name, weights in models.items():
                destination = root / name / f"{case}.json"
                if not destination.is_file():
                    run("benchmark_v2.py", "--weights", weights, "--video", dest_video,
                        "--roi", truth, "--truth", truth, "--imgsz", 416, "--single-scale",
                        "--confidence", 0.25, "--output", destination)
                result = read(destination)
                report[case][name] = {
                    **{metric: result["event_metrics"][metric] for metric in TRACKING_ERRORS},
                    "inventory": result["verification"]["inventory"],
                }
    (root / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
