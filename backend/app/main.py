import hashlib
import asyncio
import csv
import io
import json
import threading
import uuid
from pathlib import Path
from typing import Literal
import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from .orders import ROOT, CATALOG, Order, parse_order
from .counting import DEFAULTS
from .detection import load_detector
from .model_config import model_settings
from .evaluation_config import pipeline_fingerprint
from .metrics_history import read_index, report_path
from .processing import Session, video_info

app = FastAPI(title="DAMM · Verificación de picking", version="1.0.0")
uploads = ROOT / "outputs/uploads"
uploads.mkdir(parents=True, exist_ok=True)
videos = {}
sessions: dict[str, Session] = {}
start_lock = threading.Lock()


class StartRequest(BaseModel):
    order: Order
    mode: Literal["real", "simulation"] = "real"
    video_id: str | None = None
    roi: list[tuple[float, float]] = Field(min_length=3, max_length=16)
    config: dict[str, float] = Field(default_factory=dict)
    auto_advance: bool = False

    @model_validator(mode="after")
    def validate_roi(self):
        points = np.asarray(self.roi, np.float32)
        if np.any(points < 0) or np.any(points > 1) or not np.isfinite(points).all():
            raise ValueError("La ROI debe usar coordenadas normalizadas entre 0 y 1.")
        if not cv2.isContourConvex(points) or cv2.contourArea(points) < 0.01:
            raise ValueError(
                "Selecciona un polígono convexo, sin cruces, de área suficiente."
            )
        for key, value in self.config.items():
            if key not in DEFAULTS or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Parámetro de conteo inválido: {key}.")
            if key.endswith("_frames") and (value != int(value) or value > 10000):
                raise ValueError("Los fotogramas deben ser enteros entre 1 y 10000.")
            if (
                key
                in (
                    "min_confidence",
                    "class_vote_ratio",
                    "roi_overlap",
                    "stability_distance",
                    "reconcile_distance",
                    "coverage_ratio",
                )
                and value > 1
            ):
                raise ValueError(f"{key} debe ser como máximo 1.")
        return self


@app.get("/api/health")
def health():
    return {"status": "ok"}


def counting_defaults(settings):
    minimum = settings.get("min_confidence")
    return DEFAULTS if minimum is None else DEFAULTS | {"min_confidence": minimum}


@app.get("/api/config")
def config():
    try:
        defaults = counting_defaults(model_settings())
    except (ValueError, KeyError, OSError):
        defaults = DEFAULTS
    return dict(products=CATALOG, counting=defaults)


@app.get("/api/model")
async def model_status():
    import torch

    try:
        config = model_settings()
    except (ValueError, KeyError) as exc:
        return dict(
            available=False,
            message=str(exc),
            device="CUDA" if torch.cuda.is_available() else "CPU",
        )
    result = dict(
        available=False,
        path=config["path"],
        version=config["version"],
        name=config["name"],
        imgsz=config["imgsz"],
        device="CUDA" if torch.cuda.is_available() else "CPU",
    )
    if not config["weights"].exists():
        return result | dict(message="Pendiente de incorporar el modelo entrenado.")
    try:
        model, _ = await asyncio.to_thread(load_detector, config)
        del model
        return result | dict(
            available=True,
            message=f"Modelo {config['version']} compatible con el catálogo. Consulta su ficha de evaluación antes de uso industrial.",
        )
    except Exception as exc:
        return result | dict(message=str(exc))


@app.get("/api/model/metrics")
def model_metrics(evaluation: str | None = None):
    try:
        path = report_path(ROOT, evaluation)
    except ValueError:
        raise HTTPException(404, "Evaluación no encontrada.")
    if not path.is_file():
        return dict(available=False, message="Todavía no hay una evaluación guardada.")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        config = model_settings()
        matches = (
            config["weights"].is_file()
            and hashlib.sha256(config["weights"].read_bytes()).hexdigest()
            == report["model"]["sha256"]
            and config["imgsz"] == report["model"]["imgsz"]
            and all(config.get(key) == report["model"].get(key) for key in (
                "multiscale", "min_confidence", "detector_confidence", "nms_iou", "nms"
            ))
            and pipeline_fingerprint() == report["pipeline_fingerprint"]
        )
        index = read_index(ROOT)
        return dict(
            available=True,
            matches_active=matches,
            report=report,
            is_latest=evaluation is None or evaluation == index.get("latest_id"),
            selected_id=report.get("evaluation_id", evaluation),
        )
    except (ValueError, KeyError, OSError):
        raise HTTPException(503, "No se pueden leer las métricas guardadas.")


@app.get("/api/model/metrics/report")
def download_model_metrics(evaluation: str | None = None):
    try:
        path = report_path(ROOT, evaluation)
    except ValueError:
        raise HTTPException(404, "Evaluación no encontrada.")
    if not path.is_file():
        raise HTTPException(404, "Todavía no hay una evaluación guardada.")
    return FileResponse(
        path,
        filename=f"metricas-{evaluation or 'actuales'}.json",
        media_type="application/json",
    )


@app.get("/api/model/metrics/history")
def model_metrics_history():
    try:
        index = read_index(ROOT)
        config = model_settings()
        digest = (
            hashlib.sha256(config["weights"].read_bytes()).hexdigest()
            if config["weights"].is_file()
            else None
        )
        for training in index["trainings"]:
            if training["weights_sha256"] == digest:
                training["status"] = "active"
                training["status_note"] = "Pesos que utiliza actualmente la aplicación."
            elif training["status"] == "active":
                training["status"] = "previous"
                training["status_note"] = "La aplicación utiliza ahora otros pesos."
        return index
    except (ValueError, KeyError, OSError):
        raise HTTPException(503, "No se puede leer el historial de métricas.")


@app.post("/api/orders")
async def upload_order(file: UploadFile = File(...)):
    data = await file.read(2 * 1024 * 1024 + 1)
    if len(data) > 2 * 1024 * 1024:
        raise HTTPException(413, "Pedido demasiado grande (máximo 2 MB).")
    try:
        order = await asyncio.to_thread(parse_order, data, file.filename or "")
        return order.model_dump()
    except Exception as exc:
        raise HTTPException(422, f"Pedido no válido: {exc}") from exc


@app.get("/api/example")
def example(number: int = 1):
    if number not in (1, 2, 3):
        raise HTTPException(404, "Ejemplo no encontrado.")
    filename = "order.json" if number == 1 else f"order_{number}.json"
    return json.loads((ROOT / "examples" / filename).read_text(encoding="utf-8"))


@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise HTTPException(422, "Formato de vídeo no admitido.")
    video_id = uuid.uuid4().hex
    path = uploads / f"{video_id}{suffix}"
    try:
        size = 0
        with path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > 2 * 1024**3:
                    raise ValueError("El límite por vídeo es 2 GB.")
                out.write(chunk)
        meta = await asyncio.to_thread(video_info, path)
        videos[video_id] = (path, meta)
        return meta | dict(
            id=video_id,
            filename=file.filename,
            preview=f"/api/videos/{video_id}/preview",
        )
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/videos/{video_id}/preview")
def preview(video_id: str):
    if video_id not in videos:
        raise HTTPException(404, "Vídeo no encontrado.")
    return FileResponse(videos[video_id][0].with_suffix(".jpg"))


@app.post("/api/sessions")
def start(request: StartRequest):
    with start_lock:
        return start_session(request)


def start_session(request: StartRequest):
    if any(s.worker.is_alive() for s in sessions.values()):
        raise HTTPException(409, "Detén el análisis activo antes de iniciar otro.")
    if request.mode == "real" and request.video_id not in videos:
        raise HTTPException(422, "Carga un vídeo antes de iniciar el análisis real.")
    config = request.config
    if request.mode == "real":
        try:
            settings = model_settings()
            model, _ = load_detector(settings)
            config = counting_defaults(settings) | config
            del model
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc
    path, meta = videos[request.video_id] if request.mode == "real" else (None, None)
    sid = uuid.uuid4().hex
    session = Session(
        sid,
        request.order,
        request.mode,
        request.roi,
        config,
        request.auto_advance,
        path,
        meta,
    )
    sessions[sid] = session
    session.worker.start()
    return dict(id=sid)


def get_session(sid):
    if sid not in sessions:
        raise HTTPException(
            404, "Sesión no encontrada; las sesiones activas viven en memoria."
        )
    return sessions[sid]


@app.get("/api/sessions/{sid}")
def state(sid: str):
    return get_session(sid).snapshot()


@app.get("/api/sessions/{sid}/ar")
def ar_frame(sid: str, response: Response, after: int = 0):
    response.headers["Cache-Control"] = "no-store"
    return get_session(sid).ar_snapshot(after)


class Control(BaseModel):
    action: Literal["pause", "resume", "stop", "confirm", "review", "finish"]
    alert_id: int | None = None


@app.post("/api/sessions/{sid}/control")
def control(sid: str, command: Control):
    try:
        get_session(sid).control(command.action, command.alert_id)
    except (ValueError, StopIteration) as exc:
        raise HTTPException(422, str(exc) or "Alerta no encontrada.") from exc
    return {"ok": True}


@app.websocket("/api/sessions/{sid}/ws")
async def stream(websocket: WebSocket, sid: str):
    await websocket.accept()
    session = sessions.get(sid)
    if session is None:
        await websocket.close(code=1008)
        return
    version = -1
    try:
        while True:
            data = session.snapshot()
            if data["version"] != version:
                await websocket.send_json(data)
                version = data["version"]
            await asyncio.sleep(0.15)
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.get("/api/sessions/{sid}/download/{kind}")
def download(sid: str, kind: str):
    session = get_session(sid)
    if kind == "video":
        if session.worker.is_alive():
            raise HTTPException(409, "Espera a que el vídeo termine de escribirse.")
        path = session.directory / "annotated.avi"
        if not path.exists():
            raise HTTPException(404, "Vídeo no disponible.")
        return FileResponse(
            path, filename=f"{sid}-anotado.avi", media_type="video/x-msvideo"
        )
    if kind in ("report", "events"):
        with session.lock:
            session.save()
        return FileResponse(
            session.directory / ("report.json" if kind == "report" else "events.json"),
            filename=f"{sid}-{kind}.json",
        )
    if kind == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["sku", "producto", "esperado", "detectado", "diferencia"])
        data = session.snapshot()
        for sku in data["expected"].keys() | data["inventory"].keys():
            expected, detected = (
                data["expected"].get(sku, 0),
                data["inventory"].get(sku, 0),
            )
            writer.writerow(
                [sku, PRODUCT_NAME(sku), expected, detected, detected - expected]
            )
        return Response(
            "\ufeff" + buffer.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=informe.csv"},
        )
    raise HTTPException(404, "Descarga no encontrada.")


def PRODUCT_NAME(sku):
    return next((p["product"] for p in CATALOG if p["sku"] == sku), sku)


dist = ROOT / "frontend/dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
