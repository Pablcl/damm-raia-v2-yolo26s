"""Color support within a neural detection; never creates boxes or raises confidence."""

import cv2
import numpy as np


def crate_color(frame, box):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, int(x1 * w)), min(w, int(x2 * w))
    y1, y2 = max(0, int(y1 * h)), min(h, int(y2 * h))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None
    patch = frame[y1:y2, x1:x2]
    # Several parts of the crate contribute, not a single pixel or the full scene.
    patch = cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    red = float(np.mean(((hue <= 10) | (hue >= 170)) & (sat >= 100) & (val >= 65)))
    yellow = float(np.mean((hue >= 18) & (hue <= 40) & (sat >= 100) & (val >= 80)))
    dark = float(np.mean((val <= 65) & (sat <= 130)))
    if red >= 0.22 and red >= yellow * 2:
        return "red"
    if yellow >= 0.22 and yellow >= red * 2:
        return "yellow"
    if dark >= 0.55 and max(red, yellow) < 0.08:
        return "dark"
    return None
