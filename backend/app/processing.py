"""One background worker, bounded frame transport, serialized control commands."""

import base64
import json
import queue
import threading
import time
from pathlib import Path
import cv2
import numpy as np
from .ar import frame_markers
from .counting import EventCounter
from .detection import Detector
from .orders import ROOT, PRODUCTS
from .verification import Verification


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("No se puede abrir el vídeo.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok or fps <= 0 or total <= 0:
            raise ValueError(
                "El vídeo no contiene fotogramas válidos o metadatos utilizables."
            )
        height, width = frame.shape[:2]
        if width * height > 3840 * 2160:
            raise ValueError("El prototipo admite vídeos de hasta 4K.")
        cv2.imwrite(str(path.with_suffix(".jpg")), frame)
        return dict(
            fps=fps,
            total_frames=total,
            width=width,
            height=height,
            duration=total / fps,
        )
    finally:
        cap.release()


class Session:
    def __init__(
        self,
        session_id,
        order,
        mode,
        roi,
        config,
        auto,
        video=None,
        metadata=None,
        check_sequence=False,
        output_directory=None,
        detector_factory=None,
    ):
        self.id = session_id
        self.mode = mode
        self.verifier = Verification(order, auto, check_sequence=check_sequence)
        self.counter = EventCounter(roi, config)
        self.roi = roi
        self.video = video
        self.metadata = metadata or dict(total_frames=24, fps=1, duration=24)
        self.status = "starting"
        self.error = None
        self.frame = None
        self.ar_frame = None
        self.frame_number = 0
        self.video_time = 0.0
        self.elapsed = 0.0
        self.version = 0
        self.model_info = None
        self.detector_factory = detector_factory or Detector
        self.lock = threading.RLock()
        self.commands = queue.Queue()
        self.directory = (
            Path(output_directory)
            if output_directory is not None
            else ROOT / "outputs" / session_id
        )
        self.directory.mkdir(parents=True)
        self.worker = threading.Thread(target=self.run, daemon=True)

    def snapshot(self):
        with self.lock:
            return self.verifier.snapshot() | dict(
                id=self.id,
                mode=self.mode,
                status=self.status,
                error=self.error,
                frame_number=self.frame_number,
                video_time=self.video_time,
                total_frames=self.metadata["total_frames"],
                video_progress=min(
                    1, self.frame_number / self.metadata["total_frames"]
                ),
                roi=self.roi,
                model=self.model_info,
                counting_config=self.counter.config,
                counting_policy="placement_memory_v2",
                video_metadata=self.metadata,
                elapsed=self.elapsed,
                processing_fps=self.frame_number / max(self.elapsed, 0.001),
                version=self.version,
                frame=self.frame,
            )

    def ar_snapshot(self, after):
        with self.lock:
            frame = self.ar_frame
            return dict(
                status=self.status, mode=self.mode, error=self.error,
                frame=frame if frame and frame["number"] > after else None,
            )

    def save(self):
        data = self.snapshot()
        data.pop("frame", None)
        (self.directory / "report.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.directory / "events.json").write_text(
            json.dumps(data["events"], ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def control(self, action, alert_id=None):
        with self.lock:
            if action == "confirm":
                self.verifier.confirm(self.video_time)
            elif action == "review":
                self.verifier.review(alert_id, self.video_time)
            elif action == "finish":
                if self.status not in ("completed", "stopped"):
                    raise ValueError("Detén el vídeo antes de finalizar el pedido.")
                self.finish_order()
            else:
                if not self.worker.is_alive():
                    raise ValueError(
                        "Esta sesión ya ha terminado. Reinicia para crear otra."
                    )
                self.commands.put(action)
            self.version += 1
            self.save()

    def finish_order(self):
        if not self.verifier.finalized and self.mode == "real":
            for event in self.counter.closing_events(self.video_time):
                self.verifier.apply(event)
        self.verifier.finish(self.video_time)

    def controls(self):
        while not self.commands.empty():
            action = self.commands.get_nowait()
            if action == "pause" and self.status == "running":
                self.status = "paused"
            elif action == "resume" and self.status == "paused":
                self.status = "running"
            elif action == "stop":
                self.status = "stopped"
            self.version += 1

    def annotate(self, frame, detections):
        h, w = frame.shape[:2]
        points = np.asarray([(int(x * w), int(y * h)) for x, y in self.roi], np.int32)
        cv2.polylines(frame, [points], True, (77, 65, 217), 2)
        for det in detections:
            product = PRODUCTS[det.sku]
            rgb = product["color"].lstrip("#")
            color = tuple(int(rgb[i : i + 2], 16) for i in (4, 2, 0))
            x1, y1, x2, y2 = [int(v * s) for v, s in zip(det.box, (w, h, w, h))]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            uid = self.counter.aliases.get(det.track_id)
            state = self.counter.boxes[uid].state if uid else "review"
            state = {
                "deposited": "contada",
                "covered": "tapada",
                "occluded": "no visible",
                "pending": "colocandose",
                "outside": "fuera",
                "moving": "en movimiento",
                "removed": "retirada",
                "approaching": "entrando",
                "review": "por comprobar",
            }.get(state, state)
            cv2.putText(
                frame,
                f"{product['product']} #{det.track_id} {det.confidence:.0%} {state}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        if self.mode == "simulation":
            cv2.putText(
                frame,
                "SIMULACION - SIN DETECCIONES REALES",
                (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (80, 190, 255),
                2,
            )
        preview = cv2.resize(frame, (min(1100, w), int(h * min(1100, w) / w)))
        ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            self.frame = base64.b64encode(encoded).decode()
            self.ar_frame = dict(
                number=self.frame_number, time=self.video_time, jpeg=self.frame,
                markers=frame_markers(
                    self.verifier.stock, self.verifier.expected, self.counter.visible_confirmed
                ),
            )
        return frame

    def demo_event(self, step):
        # Explicit deterministic event fixture, unrelated to any uploaded footage.
        fixture = {
            2: ("placed", "SKU-001", "d1"),
            4: ("placed", "SKU-002", "wrong"),
            6: ("removed", "SKU-002", "wrong"),
            8: ("placed", "SKU-001", "d2"),
            14: ("placed", "SKU-002", "t1"),
            16: ("placed", "SKU-002", "t2"),
            20: ("placed", "SKU-003", "c1"),
            22: ("placed", "SKU-003", "c2"),
        }
        if step in fixture:
            kind, sku, box = fixture[step]
            self.verifier.apply(
                dict(
                    kind=kind,
                    sku=sku,
                    box_id=box,
                    time=self.video_time,
                    simulation=True,
                )
            )

    def run(self):
        cap = writer = None
        started = time.monotonic()
        try:
            detector = self.detector_factory() if self.mode == "real" else None
            if detector is not None:
                detector.minimum_confidence = self.counter.config["min_confidence"]
            self.model_info = getattr(detector, "info", None)
            if self.video:
                cap = cv2.VideoCapture(str(self.video))
            size = (self.metadata.get("width", 960), self.metadata.get("height", 540))
            fps = self.metadata["fps"]
            writer = cv2.VideoWriter(
                str(self.directory / "annotated.avi"),
                cv2.VideoWriter_fourcc(*"MJPG"),
                fps,
                size,
            )
            if not writer.isOpened():
                raise ValueError("No se puede crear el vídeo anotado MJPEG.")
            self.status = "running"
            while self.frame_number < self.metadata["total_frames"]:
                with self.lock:
                    self.controls()
                    if self.status == "stopped":
                        break
                    paused = self.status == "paused"
                if paused:
                    time.sleep(0.05)
                    continue
                if cap:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(
                            "El vídeo terminó antes de lo indicado en sus metadatos."
                        )
                else:
                    frame = np.full((size[1], size[0], 3), (31, 38, 47), np.uint8)
                detections = detector.process(frame) if detector else []
                with self.lock:
                    self.frame_number += 1
                    self.video_time = (self.frame_number - 1) / fps
                    if detector:
                        for event in self.counter.update(detections, self.video_time):
                            self.verifier.apply(event)
                    else:
                        self.demo_event(self.frame_number)
                    frame = self.annotate(frame, detections)
                    writer.write(frame)
                    self.elapsed = time.monotonic() - started
                    self.version += 1
                if not detector:
                    time.sleep(0.6)
            with self.lock:
                if self.status != "stopped":
                    self.status = "completed"
                    self.finish_order()
                self.version += 1
        except Exception as exc:
            with self.lock:
                self.status = "error"
                self.error = str(exc)
                self.version += 1
        finally:
            if cap:
                cap.release()
            if writer:
                writer.release()
            self.elapsed = time.monotonic() - started
            self.save()
