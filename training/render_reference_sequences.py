"""Compose frame sequences on static plates extracted from the reference clips."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from render_hard_scene_sequences import FPS, SIZE, SKUS, interpolate, sprite

ROOT = Path(__file__).resolve().parents[1]
SLOTS = {
    "front_left": (410, 440), "front_right": (542, 440),
    "back_left": (423, 359), "back_right": (535, 359),
    "upper_left": (412, 374), "upper_right": (544, 374),
}
# The action order also determines which side the worker approaches from.
CASES = (
    ("pedido_mixto", (("turia","front_left"),("damm","back_right"),("cacaolat","front_right"),("turia","upper_left"))),
    ("trasera_a_delantera", (("damm","back_left"),("turia","back_right"),("cacaolat","front_left"),("damm","front_right"))),
    ("dos_turia_apiladas", (("turia","front_right"),("turia","upper_right"))),
    ("dos_damm_apiladas", (("damm","front_left"),("damm","upper_left"),("cacaolat","front_right"))),
    ("ocultacion_damm", (("damm","front_right"),("pass",None),("turia","front_left"))),
    ("retirada_cacaolat", (("cacaolat","front_right"),("turia","back_left"),("remove","front_right"))),
    ("retirada_y_reposicion", (("turia","front_left"),("remove","front_left"),("turia","front_right"))),
    ("poca_luz", (("damm","back_right"),("cacaolat","front_left"),("turia","front_right"),("cacaolat","upper_left"))),
    ("baja_resolucion", (("turia","front_left"),("cacaolat","back_left"),("damm","front_right"),("damm","upper_right"))),
    ("palet_vacio", (("pass",None),)),
)


def paint(frame, item, point):
    x, y = point
    frame.alpha_composite(item, (round(x-item.width/2), round(y-item.height)))


def compose(background, assets, stock, action, local, side):
    frame = background.copy()
    kind, slot = action
    position = SLOTS.get(slot, (480, 438))
    side_x = 1170 if side else -210
    reach = (position[0] + (90 if side else -90), position[1]+62)
    if kind == "pass":
        walk = interpolate(local, .4, 3.65, (side_x, 510), (960-side_x, 510))
    elif local < 1.65:
        walk = interpolate(local, .35, 1.65, (side_x, 502), reach)
    elif local < 2.45:
        walk = reach
    else:
        walk = interpolate(local, 2.45, 3.8, reach, (side_x, 502))
    shown = dict(stock)
    carried = None
    if kind == "remove" and local >= 2.05:
        carried = shown.pop(slot), (walk[0] + (-90 if side else 90),
                                    position[1]-round(37*min(1,(local-2.05)/.55)))
    elif kind in SKUS:
        if local >= 2.15:
            shown[slot] = kind
        else:
            carried = kind, (walk[0] + (-90 if side else 90),
                             interpolate(local, 1.52, 2.15, (position[1]-56,),
                                         (position[1],))[0])
    for location, sku in sorted(shown.items(), key=lambda row: (
        row[0].startswith("upper"), SLOTS[row[0]][1]
    )):
        paint(frame, assets[sku], SLOTS[location])
    stride = 0 if walk == reach else round(4*math.sin(11*local))
    paint(frame, assets["worker"][side], (walk[0], walk[1]+stride))
    if carried:
        paint(frame, assets[carried[0]], carried[1])
    return frame


def make_case(name, actions, background, assets, output, source, index):
    dest = output / name
    frame_dir = dest / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    video = dest / f"{name}.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    assert writer.isOpened(), video
    events, stock = [], {}
    per_action = 4*FPS
    try:
        for scene, action in enumerate(actions):
            kind, slot = action
            for step in range(per_action):
                frame = compose(background, assets, stock, action, step/FPS, (scene+index)%2)
                bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGBA2BGR)
                if name == "poca_luz":
                    bgr = cv2.convertScaleAbs(bgr, alpha=.53+.09*math.cos(step/FPS))
                if name == "baja_resolucion":
                    small = cv2.resize(bgr, (320,180), interpolation=cv2.INTER_AREA)
                    bgr = cv2.resize(small, SIZE)
                number = scene * per_action + step
                assert cv2.imwrite(str(frame_dir / f"{number:05}.jpg"), bgr,
                                   [cv2.IMWRITE_JPEG_QUALITY, 78 if name=="baja_resolucion" else 94])
                writer.write(bgr)
            if kind in SKUS:
                stock[slot] = kind
                events.append(dict(kind="placed", sku=SKUS[kind], time=scene*4+math.ceil(2.15*FPS)/FPS))
            elif kind == "remove":
                sku = stock.pop(slot)
                events.append(dict(kind="removed", sku=SKUS[sku], time=scene*4+math.ceil(2.05*FPS)/FPS))
    finally:
        writer.release()
    roi = [[.32,.45],[.64,.45],[.685,.84],[.28,.84]]
    manifest = dict(provenance="Synthetic composition on a static reference frame",
                    reference=source.name, reference_frame=0, fps=FPS, frames=len(actions)*per_action,
                    roi=roi, initial_inventory={}, events=events,
                    inventory=dict(Counter(SKUS[sku] for sku in stock.values())))
    (dest/"truth.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(name, manifest["frames"], manifest["inventory"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", nargs=2, type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    materials = ROOT/"outputs/v2/experiments/hard-scenes-pilot/assets"
    assets = {sku: sprite(materials/f"{sku}.png", 137) for sku in SKUS}
    worker = sprite(materials/"worker.png", 144)
    assets["worker"] = (worker.transpose(Image.Transpose.FLIP_LEFT_RIGHT), worker)
    backgrounds = []
    for source in args.references:
        cap = cv2.VideoCapture(str(source))
        ok, image = cap.read()
        cap.release()
        assert ok, source
        backgrounds.append(Image.fromarray(cv2.cvtColor(cv2.resize(image,SIZE),cv2.COLOR_BGR2RGBA)))
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [{"filename": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in args.references]
    (args.output/"references.json").write_text(json.dumps(sources,indent=2),encoding="utf-8")
    for index,(name,actions) in enumerate(CASES[:1] if args.pilot else CASES):
        i = index % len(backgrounds)
        make_case(name, actions, backgrounds[i], assets, args.output, args.references[i], index)


if __name__ == "__main__":
    main()
