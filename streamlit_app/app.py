"""Local Streamlit client for the shared DAMM API."""

import base64
import os

import cv2
import numpy as np
import requests
import streamlit as st

API = os.environ.get("DAMM_API", "http://127.0.0.1:8001").rstrip("/")
FULL_FRAME = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]


def request(method, path, **kwargs):
    response = requests.request(method, f"{API}/api{path}", timeout=(3, 120), **kwargs)
    if not response.ok:
        raise ValueError(response.json().get("detail", response.reason))
    return response


def upload(path, file):
    return request("POST", path, files={"file": (file.name, file.getvalue())}).json()


def show_region(video):
    st.caption("Introduce los vértices en orden, con origen arriba a la izquierda.")
    with st.form("region:" + video["id"]):
        raw = st.text_area("Región del palé · un par x,y (0 a 1) por línea", "")
        if st.form_submit_button("Previsualizar y guardar región"):
            try:
                points = [[float(v) for v in line.split(",")] for line in raw.splitlines() if line.strip()]
                coords = np.asarray(points, dtype=np.float32)
                if (
                    coords.ndim != 2 or coords.shape[1] != 2 or not 3 <= len(coords) <= 16
                    or not np.isfinite(coords).all() or (coords < 0).any() or (coords > 1).any()
                    or not cv2.isContourConvex(coords) or cv2.contourArea(coords) < 0.01
                ):
                    raise ValueError("Introduce entre 3 y 16 vértices de un polígono convexo de área suficiente.")
                st.session_state.roi = points
            except ValueError as exc:
                st.session_state.pop("roi", None)
                st.error(str(exc))
    raw_image = request("GET", f"/videos/{video['id']}/preview").content
    if "roi" in st.session_state:
        image = cv2.imdecode(np.frombuffer(raw_image, np.uint8), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        points = (np.asarray(st.session_state.roi) * [width - 1, height - 1]).astype(np.int32)
        cv2.polylines(image, [points], True, (75, 215, 125), max(2, width // 400))
        raw_image = cv2.imencode(".jpg", image)[1].tobytes()
    st.image(raw_image, width="stretch")


@st.fragment(run_every=1.0)
def monitor(sid):
    path = "/sessions/" + sid
    try:
        state = request("GET", path).json()
        st.progress(state["video_progress"], text=f"Fotograma {state['frame_number']} / {state['total_frames']}")
        st.caption(f"{state['status']} · {state['result']} · {state['quantity_result']}")
        if state["error"]:
            st.error(state["error"])
        if state["frame"]:
            st.image(base64.b64decode(state["frame"]), width="stretch")
        for column, action, label, enabled in zip(
            st.columns(4),
            ("pause", "resume", "stop", "finish"),
            ("Pausar", "Reanudar", "Detener", "Finalizar"),
            (
                state["status"] == "running",
                state["status"] == "paused",
                state["status"] in ("starting", "running", "paused"),
                state["status"] == "stopped" and not state["finalized"],
            ),
        ):
            if column.button(label, disabled=not enabled, key=action):
                request("POST", path + "/control", json={"action": action})
        st.dataframe(state["rows"], hide_index=True, width="stretch")
        alerts, events = st.tabs(["Incidencias", "Eventos"])
        with alerts:
            st.dataframe(state["alerts"], hide_index=True, width="stretch")
            reviewable = [
                alert for alert in state["alerts"]
                if alert["status"] == "activa" and alert["kind"] in ("uncertain", "removal")
            ]
            if reviewable:
                by_id = {alert["id"]: alert["message"] for alert in reviewable}
                alert_id = st.selectbox("Incidencia", options=list(by_id), format_func=by_id.get)
                if st.button("Confirmar revisión física"):
                    request("POST", path + "/control", json={"action": "review", "alert_id": alert_id})
        with events:
            st.dataframe(state["events"], hide_index=True, width="stretch")
        for kind, label in (("report", "Informe JSON"), ("events", "Eventos JSON"), ("csv", "Informe CSV"), ("video", "Vídeo anotado")):
            if kind != "video" or state["status"] in ("stopped", "completed"):
                st.markdown(f"[{label}]({API}/api{path}/download/{kind})")
    except (requests.RequestException, ValueError) as exc:
        st.error(f"FastAPI: {exc}")


def main():
    st.set_page_config(page_title="DAMM · Verificación de picking", layout="wide")
    st.title("DAMM · Verificación de picking")
    setup, live = st.tabs(["Preparar sesión", "Verificación"])
    with setup:
        try:
            mode = st.radio("Modo", ["real", "simulation"], format_func={"real": "Vídeo real", "simulation": "Simulación"}.get)
            order_file = st.file_uploader("Pedido", type=["json", "csv", "xlsx", "txt"])
            load, sample = st.columns(2)
            if load.button("Cargar pedido", disabled=order_file is None):
                st.session_state.order = upload("/orders", order_file)
            if sample.button("Cargar pedido de ejemplo"):
                st.session_state.order = request("GET", "/example").json()
            order = st.session_state.get("order")
            reviewed = False
            if order:
                st.write(order["order_id"])
                st.dataframe(order["items"], hide_index=True, width="stretch")
                reviewed = st.checkbox("He revisado el pedido", key="review:" + repr(order))
            video_id = None
            roi = FULL_FRAME
            if mode == "real":
                video_file = st.file_uploader("Vídeo de la cámara del toro", type=["mp4", "avi", "mov", "mkv", "webm"])
                if st.button("Cargar vídeo", disabled=video_file is None):
                    st.session_state.video = upload("/videos", video_file)
                    st.session_state.pop("roi", None)
                if video := st.session_state.get("video"):
                    video_id = video["id"]
                    st.caption(video["filename"])
                    show_region(video)
                roi = st.session_state.get("roi")
            if st.button("Iniciar verificación", type="primary", disabled=not (reviewed and roi)):
                session = request("POST", "/sessions", json=dict(order=order, mode=mode, video_id=video_id, roi=roi)).json()
                st.session_state["session_input"] = session["id"]
                st.success("Sesión creada. Abre Verificación y copia el ID en Unity.")
        except (requests.RequestException, ValueError) as exc:
            st.error(f"FastAPI: {exc}")
    with live:
        sid = st.text_input("ID de sesión para Streamlit y Unity", key="session_input").strip()
        if len(sid) == 32 and all(char in "0123456789abcdef" for char in sid):
            st.code(sid, language=None)
            monitor(sid)
        elif sid:
            st.error("El ID debe tener 32 caracteres hexadecimales.")


if __name__ == "__main__":
    main()

