import {
  ArrowUpRight,
  Check,
  ChevronRight,
  FileText,
  Film,
  Focus,
  Loader2,
  Play,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react";
import type { VerificationController } from "../useVerification";
import { clock, UploadField } from "./ui";

export function SetupPanel({
  v,
  onSettings,
  onROI,
}: {
  v: VerificationController;
  onSettings: () => void;
  onROI: () => void;
}) {
  if (v.session)
    return (
      <aside className="session-sidebar">
        <div className="session-sidebar-heading">
          <h2>
            {v.session.finalized ? "Recuento del palé" : "Contando cajas"}
          </h2>
        </div>
        <div className="live-product-counts">
          {Object.entries(v.session.expected).map(([sku, expected]) => (
            <div key={sku}>
              <span>
                {v.products.find((p) => p.sku === sku)?.product ?? sku}
              </span>
              <strong>
                {v.session!.inventory[sku] ?? 0}
                <small> / {expected}</small>
              </strong>
            </div>
          ))}
        </div>
        <div className="session-source">
          <strong>{v.video?.filename}</strong>
        </div>
        <div className="session-sidebar-actions">
          <button
            className="inline-link"
            disabled={v.active || !!v.busy}
            onClick={v.reset}
          >
            <RotateCcw size={12} />
            Empezar de nuevo
          </button>
        </div>
      </aside>
    );
  const steps = [!!v.video, !!v.order && v.orderChecked, v.roiReady];
  return (
    <aside className="setup-panel">
      <div className="setup-heading">
        <div>
          <h2>Cargar vídeo y pedido</h2>
        </div>
        <button
          className="icon-button"
          onClick={onSettings}
          aria-label="Abrir ajustes"
        >
          <SlidersHorizontal size={18} />
        </button>
      </div>
      <div className="setup-steps">
        <section className="setup-step">
          <div className="step-title">
            <span className={steps[0] ? "step-number done" : "step-number"}>
              {steps[0] ? <Check size={12} /> : 1}
            </span>
            <h3>Vídeo</h3>
          </div>
          <UploadField
            label="Cargar vídeo"
            description="MP4, AVI, MOV, MKV, WebM"
            filename={v.video?.filename}
            detail={
              v.video
                ? `${v.video.width} × ${v.video.height} · ${clock(v.video.duration)} · ${v.video.fps.toFixed(0)} fps`
                : ""
            }
            accept=".mp4,.avi,.mov,.mkv,.webm"
            icon={Film}
            disabled={v.locked}
            busy={v.busy === "video"}
            onFile={(file) => void v.loadVideo(file)}
          />
        </section>
        <section className="setup-step">
          <div className="step-title">
            <span className={steps[1] ? "step-number done" : "step-number"}>
              {steps[1] ? <Check size={12} /> : 2}
            </span>
            <h3>Pedido</h3>
          </div>
          <UploadField
            label="Cargar pedido"
            description="JSON, CSV, XLSX, TXT"
            filename={v.orderName || undefined}
            detail={
              v.order
                ? `${v.order.items.length} productos · ${v.order.items.reduce((s, i) => s + i.quantity, 0)} cajas`
                : ""
            }
            accept=".json,.csv,.xlsx,.txt"
            icon={FileText}
            disabled={v.locked}
            busy={v.busy === "order" || v.busy === "example"}
            onFile={(file) => void v.loadOrder(file)}
          />
          <label className="example-picker">
            <span>Pedido de ejemplo</span>
            <select
              aria-label="Pedido de ejemplo"
              disabled={v.locked}
              value={/^Ejemplo [123]$/.test(v.orderName) ? v.orderName.slice(-1) : ""}
              onChange={(e) => { if (e.target.value) void v.loadExample(Number(e.target.value)); }}
            >
              <option value="" disabled>Escoger ejemplo</option>
              <option value="1">Ejemplo 1 · 6 cajas</option>
              <option value="2">Ejemplo 2 · 4 cajas</option>
              <option value="3">Ejemplo 3 · 5 cajas</option>
            </select>
          </label>
          {v.order && (
            <label className="check-control">
              <input
                type="checkbox"
                checked={v.orderChecked}
                disabled={v.locked}
                onChange={(e) => v.setOrderChecked(e.target.checked)}
              />
              <span>He revisado los datos del pedido</span>
            </label>
          )}
        </section>
        <section className="setup-step">
          <div className="step-title">
            <span className={steps[2] ? "step-number done" : "step-number"}>
              {steps[2] ? <Check size={12} /> : 3}
            </span>
            <h3>Región de carga</h3>
          </div>
          <button
            className="region-button"
            disabled={v.locked || !v.video}
            onClick={onROI}
          >
            <Focus size={19} />
            <span>
              <strong>
                {v.roiReady
                  ? "Zona de carga configurada"
                  : "Definir región de carga"}
              </strong>
              <small>
                {v.video
                  ? "Selecciona los vértices sobre el vídeo"
                  : "Primero, carga el vídeo del proceso"}
              </small>
            </span>
            <ChevronRight size={15} />
          </button>
        </section>
      </div>
      <div className="setup-bottom">
        {!v.model?.available && (
          <div className="model-notice">
            <i />
            <span>
              {v.model
                ? "Detección de cajas no disponible"
                : "Comprobando modelo…"}
              <small>
                {v.model
                  ? "Consulta el estado en Configuración."
                  : "Espera a que termine la comprobación."}
              </small>
            </span>
          </div>
        )}

        {v.session ? (
          <button
            className="button primary full"
            disabled={v.active || !!v.busy}
            onClick={v.reset}
          >
            <RotateCcw size={16} />
            Nueva verificación
            <ArrowUpRight size={15} />
          </button>
        ) : (
          <button
            className="button primary full"
            disabled={!v.canStart}
            onClick={() => void v.start()}
          >
            {v.busy === "start" ? (
              <Loader2 size={16} className="spin" />
            ) : (
              <Play size={16} fill="currentColor" />
            )}
            Iniciar verificación
            <ArrowUpRight size={15} />
          </button>
        )}
      </div>
    </aside>
  );
}
