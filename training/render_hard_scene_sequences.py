"""Render coherent diagnostic clips from separate background and alpha assets."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZE = (960, 540)
FPS = 24
ROI = [[.355, .23], [.645, .23], [.67, .49], [.33, .49]]
SKUS = {"damm": "SKU-001", "turia": "SKU-002", "cacaolat": "SKU-003"}


def interpolate(t, start, end, origin, destination):
    p = max(0, min(1, (t - start) / (end - start)))
    p = p * p * (3 - 2 * p)
    return tuple(round(a + (b - a) * p) for a, b in zip(origin, destination))


def sprite(path, width):
    im = Image.open(path).convert("RGBA")
    alpha = im.getchannel("A")
    assert alpha.getextrema()[0] == 0, path
    bounds = alpha.point(lambda value: 255 if value > 32 else 0).getbbox()
    im = im.crop(bounds)
    return im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)


def objects(case, t):
    if case in ("occlusion", "empty"):
        if case == "occlusion":
            yield "damm", (480, 243)
            yield "worker", (
                interpolate(t, 1, 3.4, (-150, 450), (490, 450))
                if t < 3.7 else interpolate(t, 3.7, 6.4, (490, 450), (1110, 450))
            )
        else:
            yield "worker", interpolate(t, 1, 6, (-150, 400), (1110, 400))
    elif case == "stack":
        yield "turia", (470, 247)
        upper = interpolate(t, 1, 4.1, (-110, 178), (510, 178))
        if t < 4.1:
            yield "worker", (upper[0] - 75, 337)
        else:
            yield "worker", interpolate(t, 4.1, 6.4, (435, 337), (-160, 337))
        yield "turia", upper
    else:
        crate = interpolate(t, 2.8, 6.4, (480, 240), (1080, 185))
        worker = interpolate(t, 0.6, 2.8, (1100, 335), (570, 335))
        yield "worker", worker if t < 2.8 else (crate[0] + 90, crate[1] + 95)
        yield "cacaolat", crate


def visible_boxes(layers):
    covered = Image.new("1", SIZE)
    boxes = []
    for identity, name, alpha, offset in reversed(layers):
        mask = Image.new("1", SIZE)
        mask.paste(alpha, offset)
        visible = np.asarray(mask) & ~np.asarray(covered)
        covered = Image.fromarray(np.asarray(covered) | np.asarray(mask))
        if name not in SKUS:
            continue
        top, left = np.nonzero(visible)
        if len(top) < 0.25 * np.count_nonzero(np.asarray(alpha)):
            continue
        boxes.append(dict(sku=SKUS[name], identity=identity, box=[
            int(left.min()) / SIZE[0], int(top.min()) / SIZE[1],
            int(left.max() + 1) / SIZE[0], int(top.max() + 1) / SIZE[1],
        ]))
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    background = Image.open(args.assets / "background.png").convert("RGBA").resize(SIZE)
    assets = {name: sprite(args.assets / f"{name}.png", width)
              for name, width in {"worker": 192, "damm": 125, "turia": 125, "cacaolat": 125}.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    for case, initial, action, final in (
        ("occlusion", "damm", None, {"damm": 1}),
        ("stack", "turia", ("placed", "turia", 4.1), {"turia": 2}),
        ("removal", "cacaolat", ("removed", "cacaolat", 4.1), {}),
        ("empty", None, None, {}),
    ):
        events = [dict(kind="placed", sku=SKUS[initial], time=0)] if initial else []
        if action:
            kind, sku, t = action
            events.append(dict(kind=kind, sku=SKUS[sku], time=t))
        manifest = dict(provenance="Synthetic sprite composite, development only", roi=ROI,
                        inventory={SKUS[k]: v for k, v in final.items()},
                        initial_inventory={SKUS[initial]: 1} if initial else {}, events=events)
        samples = {}
        out = cv2.VideoWriter(str(args.output / f"{case}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
        assert out.isOpened()
        try:
            for idx in range(FPS * 8):
                frame = background.copy()
                layers = []
                occurrence = {}
                for name, (x, y) in objects(case, idx / FPS):
                    item = assets[name]
                    offset = (x - item.width // 2, y - item.height)
                    frame.alpha_composite(item, offset)
                    occurrence[name] = occurrence.get(name, 0) + 1
                    if idx % (FPS // 2) == 0:
                        layers.append((f"{name}-{occurrence[name]}", name,
                                       item.getchannel("A").point(lambda x: 255 if x >= 128 else 0).convert("1"),
                                       offset))
                if idx % (FPS // 2) == 0:
                    samples[idx] = visible_boxes(layers)
                out.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGBA2BGR))
        finally:
            out.release()
        manifest["frame_reference"] = samples
        (args.output / f"{case}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
