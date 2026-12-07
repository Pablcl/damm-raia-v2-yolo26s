import {
  Check,
  Focus,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  Square,
  Undo2,
  Video,
} from "lucide-react";
import { useRef } from "react";
import type { VerificationController } from "../useVerification";
import { clock, Status } from "./ui";

const stateNames: Record<string, string> = {
  starting: "Preparando",
  running: "Procesando",
  paused: "En pausa",
  completed: "Finalizado",
  stopped: "Detenido",
  error: "Error",
};
export function VisionStage({ v }: { v: VerificationController }) {
  const host = useRef<HTMLDivElement>(null);
  const source = v.session?.frame
    ? `data:image/jpeg;base64,${v.session.frame}`
    : v.video && v.mode === "real"
      ? v.video.preview
      : undefined;
  return (
    <section className="vision-panel">
      <div className="vision-top">
        <div>
          <h2>Vídeo</h2>
        </div>
        {v.session && (
          <Status
            tone={
              v.session?.status === "running"
                ? "lime"
                : v.session?.status === "error"
                  ? "danger"
                  : "muted"
            }
          >
            {stateNames[v.session.status]}
          </Status>
        )}
      </div>
      <div
        ref={host}
        id="vision-canvas"
        className={`vision-canvas ${v.editing ? "is-editing" : ""} ${source ? "has-source" : ""}`}
        style={{
          aspectRatio:
            v.video && v.mode === "real"
              ? `${v.video.width}/${v.video.height}`
              : "16/9",
        }}
        onClick={(e) => {
          if (!v.editing || v.locked || v.roi.length >= 16) return;
          const bounds = e.currentTarget.getBoundingClientRect();
          v.setRoi([
            ...v.roi,
            [
              (e.clientX - bounds.left) / bounds.width,
              (e.clientY - bounds.top) / bounds.height,
            ],
          ]);
          v.setRoiReady(false);
        }}
      >
        {source ? (
          <img
            className="video-frame"
            src={source}
            alt="Fotograma del vídeo de verificación"
          />
        ) : (
          <div className="vision-empty" aria-label="Sin vídeo">
            <Video size={38} strokeWidth={1.2} />
          </div>
        )}
        {source && !v.session?.frame && (v.editing || v.roiReady) && (
          <svg
            className="roi-overlay"
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
          >
            <polygon
              points={v.roi.map((p) => `${p[0] * 100},${p[1] * 100}`).join(" ")}
              fill="#ef444422"
              stroke="#ef4444"
              strokeWidth=".35"
            />
            {v.roi.map((p, i) => (
              <circle
                key={i}
                cx={p[0] * 100}
                cy={p[1] * 100}
                r=".7"
                fill="#ef4444"
              />
            ))}
          </svg>
        )}

        {v.editing && (
          <div className="region-toolbar" onClick={(e) => e.stopPropagation()}>
            <span>
              <Focus size={14} />
              {v.roi.length} vértices · selecciona el contorno
            </span>
            <button
              aria-label="Deshacer vértice"
              disabled={!v.roi.length}
              onClick={() => v.setRoi(v.roi.slice(0, -1))}
            >
              <Undo2 size={16} />
            </button>
            <button onClick={v.cancelROI}>Cancelar</button>
            <button className="save-region" onClick={v.saveROI}>
              <Check size={14} />
              Guardar región
            </button>
          </div>
        )}
      </div>
      <div className="player-controls">
        <div className="playback-buttons">
          <button
            className="play-toggle"
            disabled={!v.active || !!v.busy}
            aria-label={v.session?.status === "paused" ? "Reanudar" : "Pausar"}
            onClick={() =>
              void v.control(
                v.session?.status === "paused" ? "resume" : "pause",
              )
            }
          >
            {v.session?.status === "paused" ? (
              <Play size={15} fill="currentColor" />
            ) : (
              <Pause size={15} fill="currentColor" />
            )}
          </button>
          <button
            disabled={!v.active || !!v.busy}
            onClick={() => void v.control("stop")}
            aria-label="Detener"
          >
            <Square size={14} />
          </button>
          <button
            disabled={v.active || !v.session}
            onClick={v.reset}
            aria-label="Reiniciar"
          >
            <RotateCcw size={15} />
          </button>
        </div>
        <span className="timecode">
          {clock(v.session?.video_time ?? 0)}
          <span>
            /{" "}
            {clock(
              v.session
                ? v.session.total_frames /
                    (v.session.mode === "simulation" ? 1 : (v.video?.fps ?? 1))
                : (v.video?.duration ?? 0),
            )}
          </span>
        </span>
        <div className="player-track">
          <span
            style={{ width: `${(v.session?.video_progress ?? 0) * 100}%` }}
          />
        </div>
        <button
          className="expand-button"
          aria-label="Pantalla completa"
          disabled={!source}
          onClick={() =>
            void host.current
              ?.requestFullscreen()
              .catch(() =>
                v.setError(
                  "El navegador no permite pantalla completa en esta ventana.",
                ),
              )
          }
        >
          <Maximize2 size={16} />
        </button>
      </div>
      {v.session && (
        <details>
          <summary>ID de sesión para Unity y Streamlit</summary>
          <code>{v.session.id}</code>
        </details>
      )}
      {v.session && (
        <div className="vision-footer">
          <span>
            {v.session.frame_number} / {v.session.total_frames} fotogramas
          </span>
          <span>{v.session.processing_fps.toFixed(1)} fps</span>
        </div>
      )}
    </section>
  );
}
