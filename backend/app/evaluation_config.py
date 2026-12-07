"""Fingerprint inference and counting code/configuration without loading YOLO."""

import hashlib
from .orders import ROOT

FILES = [
    "backend/app/detection.py",
    "backend/app/multiscale.py",
    "backend/app/color_support.py",
    "backend/app/counting.py",
    "backend/app/verification.py",
    "backend/app/processing.py",
    "backend/app/model_config.py",
    "backend/app/config/counting.json",
    "backend/app/config/products.json",
]


def pipeline_fingerprint():
    digest = hashlib.sha256()
    for name in FILES:
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()
