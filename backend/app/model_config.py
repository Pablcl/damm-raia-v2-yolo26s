"""Versioned local detector selection, with legacy best.pt fallback."""

import json
import os
import re
from .orders import ROOT


def model_settings():
    directory = (ROOT / "models").resolve()
    profile = os.environ.get("DAMM_MODEL_PROFILE")
    if profile and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", profile):
        raise ValueError("Nombre de perfil de modelo inválido.")
    active = directory / "profiles" / f"{profile}.json" if profile else directory / "active.json"
    if profile and not active.is_file():
        raise ValueError(f"No existe el perfil de modelo {profile}.")
    config = (
        json.loads(active.read_text(encoding="utf-8"))
        if active.exists()
        else {"weights": "best.pt", "version": "manual", "imgsz": 640}
    )
    if not profile and "profile" in config:
        profile = config["profile"]
        if not isinstance(profile, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", profile):
            raise ValueError("Nombre de perfil de modelo inválido.")
        selected = directory / "profiles" / f"{profile}.json"
        if not selected.is_file():
            raise ValueError(f"No existe el perfil de modelo {profile}.")
        config = json.loads(selected.read_text(encoding="utf-8"))
    weights = (directory / config["weights"]).resolve()
    if not weights.is_relative_to(directory):
        raise ValueError("Los pesos deben encontrarse dentro del directorio models.")
    size = config.get("imgsz", 512)
    if not isinstance(size, int) or size < 128 or size > 1536 or size % 32:
        raise ValueError("imgsz debe ser múltiplo de 32 entre 128 y 1536.")
    multiscale = config.get("multiscale", True)
    if not isinstance(multiscale, bool):
        raise ValueError("multiscale debe ser booleano.")
    minimum = config.get("min_confidence")
    if minimum is not None and (type(minimum) not in (int, float) or not 0 < minimum <= 1):
        raise ValueError("min_confidence debe estar entre 0 y 1.")
    for key in ("detector_confidence", "nms_iou"):
        value = config.get(key)
        if value is not None and (type(value) not in (int, float) or not 0 < value <= 1):
            raise ValueError(f"{key} debe estar entre 0 y 1.")
    if "nms" in config and not isinstance(config["nms"], bool):
        raise ValueError("nms debe ser booleano.")
    return dict(
        profile=profile,
        name=config.get("name", config.get("version", "manual")),
        detector_confidence=config.get("detector_confidence", 0.1),
        nms_iou=config.get("nms_iou"),
        nms=config.get("nms"),
        weights=weights,
        path=weights.relative_to(ROOT).as_posix(),
        version=config.get("version", "manual"),
        imgsz=size,
        multiscale=multiscale,
        min_confidence=minimum,
    )
