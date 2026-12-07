import { Info, RefreshCw, ShieldCheck } from "lucide-react";
import type { VerificationController } from "../useVerification";
import { SectionTitle, Status } from "./ui";

const percentages = new Set([
  "min_confidence",
  "stability_distance",
  "reconcile_distance",
  "class_vote_ratio",
  "roi_overlap",
  "coverage_ratio",
]);
const names: Record<string, [string, string]> = {
  class_vote_seconds: ["Tiempo de detecciones para decidir el producto (s)", "Combina lo que reconoce en este intervalo reciente. El color solo apoya coincidencias dentro de una caja detectada; nunca crea cajas."],
  coverage_ratio: ["Parte tapada por otra caja para conservar el seguimiento (%)", "Si otra caja colocada después cubre esta parte y sigue visible, se conserva el conteo sin pedir revisión. Si no hay una explicación visible, se avisa."],
  confirmation_gap_seconds: [
    "Interrupción breve permitida al detectar (s)",
    "Si la detección falla un instante y la misma caja reaparece quieta, continúa la espera. Una interrupción mayor la reinicia. Solo se cuentan cajas observadas, nunca una caja desaparecida.",
  ],
  min_confidence: [
    "Seguridad mínima para detectar una caja (%)",
    "Con 50 %, se ignoran las detecciones con menos del 50 % de confianza. Subirlo puede reducir errores, pero también dejar cajas sin contar.",
  ],
  confirm_frames: [
    "Imágenes necesarias antes de contar",
    "La caja debe verse estable en este número de imágenes del vídeo y durante el tiempo indicado abajo.",
  ],
  confirm_seconds: [
    "Tiempo quieta antes de contar (s)",
    "Segundos que debe permanecer estable dentro de la zona marcada. También debe cumplir el número de imágenes.",
  ],
  stability_distance: [
    "Movimiento permitido al contar (%)",
    "Distancia máxima entre posiciones recientes del centro de la caja, como porcentaje del ancho y alto del vídeo. Un valor menor exige más estabilidad.",
  ],
  exit_frames: [
    "Imágenes seguidas fuera del palé",
    "La caja debe verse fuera de la zona marcada durante estas imágenes para considerar que se ha retirado.",
  ],
  exit_seconds: [
    "Tiempo fuera antes de descontar (s)",
    "También debe permanecer fuera este tiempo. Desaparecer detrás de otra caja no confirma una retirada.",
  ],
  occlusion_seconds: [
    "Tiempo sin ver una caja antes de avisar (s)",
    "Si una caja ya contada deja de verse durante este tiempo, se pide una revisión. No se descuenta automáticamente.",
  ],
  reconcile_seconds: [
    "Tiempo para reconocer una caja que reaparece (s)",
    "Si el seguimiento le asigna otro número, se intenta asociarla con una caja anterior durante este intervalo para evitar contarla dos veces.",
  ],
  reconcile_distance: [
    "Distancia para reconocer la misma caja (%)",
    "Distancia máxima entre la posición anterior y la nueva, como porcentaje del ancho y alto del vídeo. Las coincidencias dudosas requieren revisión.",
  ],
  class_vote_ratio: [
    "Coincidencias necesarias para decidir el producto (%)",
    "Con 70 %, al menos 7 de cada 10 detecciones recientes deben indicar el mismo producto: DAMM, TURIA o CACAOLAT.",
  ],
  roi_overlap: [
    "Parte mínima de la caja dentro de la zona (%)",
    "También se considera dentro si la base de la caja toca la zona marcada. Este porcentaje permite aceptar cajas que se solapan con ella.",
  ],
};
export function SettingsView({ v }: { v: VerificationController }) {
  return (
    <div className="settings-layout">
      <div>
        <details className="settings-section advanced-settings">
          <summary>Ajustes avanzados del conteo</summary>
          <p className="settings-description">
            No necesitas cambiar estos valores para empezar. Los cambios se
            aplican a la próxima comprobación.
          </p>
          {v.locked && (
            <div className="settings-lock">
              <Info size={15} />
              Finaliza y crea una nueva verificación para editar los parámetros.
            </div>
          )}
          <div className="parameter-grid">
            {Object.entries(v.config).map(([key, value]) => (
              <label className="parameter" key={key}>
                <span>{names[key]?.[0] ?? key}</span>
                <input
                  type="number"
                  value={
                    percentages.has(key)
                      ? Number((value * 100).toFixed(4))
                      : value
                  }
                  min={
                    key.endsWith("_frames")
                      ? 1
                      : percentages.has(key)
                        ? 0.1
                        : 0.001
                  }
                  max={
                    key.endsWith("_frames")
                      ? 10000
                      : percentages.has(key)
                        ? 100
                        : undefined
                  }
                  step={
                    key.endsWith("_frames")
                      ? 1
                      : percentages.has(key)
                        ? 0.1
                        : 0.01
                  }
                  disabled={v.locked}
                  onChange={(e) =>
                    v.setConfig({
                      ...v.config,
                      [key]:
                        Number(e.target.value) /
                        (percentages.has(key) ? 100 : 1),
                    })
                  }
                />
                <small>{names[key]?.[1]}</small>
              </label>
            ))}
          </div>
        </details>
      </div>
      <aside>
        <section className="model-card">
          <div className="model-card-symbol">
            <ShieldCheck size={29} strokeWidth={1.3} />
          </div>
          <h2>
            {v.model?.available
              ? "Listo para contar cajas"
              : "Detección no disponible"}
          </h2>
          <p>
            {v.model?.available
              ? "Puedes analizar vídeos para contar cajas DAMM, TURIA y CACAOLAT."
              : (v.model?.message ??
                "Comprobando si se pueden detectar cajas…")}
          </p>
          <button
            className="button secondary full"
            disabled={v.active || !!v.busy}
            onClick={() => void v.refreshModel()}
          >
            <RefreshCw size={14} />
            Comprobar detección
          </button>
          <details className="technical-details">
            <summary>Detalles técnicos</summary>
            <p>
              Modelo {v.model?.version ?? "—"} · {v.model?.device ?? "—"} ·{" "}
              {v.model?.imgsz ?? "—"} px
            </p>
            <code>{v.model?.path ?? "—"}</code>
          </details>
        </section>
        <section className="catalog-card">
          <SectionTitle title="Catálogo de productos" />
          {v.products.map((p) => (
            <div className="catalog-item" key={p.sku}>
              <span style={{ background: p.color }} />
              <b>{p.product}</b>
              <small>{p.sku}</small>
            </div>
          ))}
          <p>
            Estos son los productos que el sistema puede reconocer. El código
            identifica cada producto en el pedido.
          </p>
        </section>
      </aside>
    </div>
  );
}
