"""Ultralytics and ByteTrack adapter. Never downloads generic weights for inference."""

from pathlib import Path
from .orders import ROOT, CATALOG
from .counting import Detection
from .model_config import model_settings
from .multiscale import corroborate
from .color_support import crate_color
import hashlib


def load_detector(config=None):
    weights = (config or model_settings())["weights"]
    if not weights.is_file():
        raise ValueError(
            f"Falta {weights.name}: incorpora los pesos entrenados para las tres referencias."
        )
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(6)
    model = YOLO(str(weights))
    names = {int(k): str(v).casefold() for k, v in model.names.items()}
    wanted = {p["class_id"]: p["class_name"].casefold() for p in CATALOG}
    if model.task != "detect" or names != wanted:
        raise ValueError(
            f"Modelo incompatible: se esperan clases {wanted}; recibidas {names}."
        )
    return model, "0" if torch.cuda.is_available() else "cpu"


class Detector:
    def __init__(self, config=None):
        config = config or model_settings()
        self.model, self.device = load_detector(config)
        self.imgsz = config["imgsz"]
        self.info = {key: value for key, value in config.items() if key != "weights"}
        self.info["sha256"] = hashlib.sha256(config["weights"].read_bytes()).hexdigest()
        self.products = {p["class_id"]: p for p in CATALOG}
        self.secondary = load_detector(config)[0] if config.get("multiscale", True) else None
        self.secondary_imgsz = min(1536, ((self.imgsz * 5 // 4 + 31) // 32) * 32)
        self.minimum_confidence = config.get("min_confidence") or 0.5
        self.inference_options = dict(conf=config.get("detector_confidence", 0.1))
        if config.get("nms_iou") is not None:
            self.inference_options["iou"] = config["nms_iou"]
        if config.get("nms") is not None:
            self.inference_options["nms"] = config["nms"]
        self.color_skus = {
            p["visual_color"]: p["sku"] for p in CATALOG if p.get("visual_color")
        }
        self.info["color_policy"] = "localized_agreement_only_v1"
        self.info["inference_policy"] = (
            "corroborated_multiscale_v1" if self.secondary else "single_scale"
        )
        self.info["secondary_imgsz"] = self.secondary_imgsz if self.secondary else None
        # Register before track() adds ByteTrack: merge independent predictions
        # before assigning identities, never merge tracked boxes or count twice.
        if self.secondary is not None:
            self.model.add_callback(
                "on_predict_postprocess_end", self.corroborate_predictions
            )

    def corroborate_predictions(self, predictor):
        for result in predictor.results:
            if (
                not len(result.boxes)
                or not (result.boxes.conf < self.minimum_confidence).any()
            ):
                continue
            extra = self.secondary.predict(
                result.orig_img,
                imgsz=self.secondary_imgsz,
                rect=False,
                device=self.device,
                conf=0.1,
                verbose=False,
            )[0]
            result.update(
                boxes=corroborate(
                    result.boxes.data, extra.boxes.data, self.minimum_confidence
                )
            )

    def process(self, frame):
        result = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=self.device,
            imgsz=self.imgsz,
            verbose=False,
            **self.inference_options,
        )[0]
        detections = []
        height, width = frame.shape[:2]
        for box in result.boxes:
            if box.id is None:
                continue
            cls = int(box.cls.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(
                    int(box.id.item()),
                    self.products[cls]["sku"],
                    float(box.conf.item()),
                    (x1 / width, y1 / height, x2 / width, y2 / height),
                    color_sku=self.color_skus.get(
                        crate_color(
                            frame, (x1 / width, y1 / height, x2 / width, y2 / height)
                        )
                    ),
                )
            )
        return detections
