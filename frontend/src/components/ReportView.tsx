import {
  ArrowDownToLine,
  FileJson,
  FileSpreadsheet,
  Film,
  ListTree,
} from "lucide-react";
import type { VerificationController } from "../useVerification";

export function SessionDownloads({ v }: { v: VerificationController }) {
  const s = v.session;
  if (!s) return null;
  return (
    <section className="session-results">
      <div className="session-result-heading">
        <h2>{s.finalized ? `Resultado: ${s.result}` : "Descargar datos"}</h2>
        {!s.finalized && <span>Datos hasta este momento</span>}
        {s.finalized && !!s.review_alerts && (
          <span>
            {s.quantity_result} · {s.review_alerts} avisos por detecciones
            dudosas
          </span>
        )}
      </div>
      <div className="session-downloads">
        {[
          { kind: "csv", title: "Cantidades (CSV)", icon: FileSpreadsheet },
          { kind: "video", title: "Vídeo con detecciones", icon: Film },
          { kind: "report", title: "Datos completos (JSON)", icon: FileJson },
          { kind: "events", title: "Movimientos (JSON)", icon: ListTree },
        ].map(({ kind, title, icon: Icon }) => {
          const disabled = kind === "video" && v.active;
          return (
            <a
              key={kind}
              className={`export-item ${disabled ? "disabled" : ""}`}
              href={
                disabled ? undefined : `/api/sessions/${v.sid}/download/${kind}`
              }
              aria-disabled={disabled}
              download
            >
              <Icon size={18} />
              <span>
                <strong>{title}</strong>
                {disabled && <small>Cuando termine el vídeo</small>}
              </span>
              <ArrowDownToLine size={15} />
            </a>
          );
        })}
      </div>
      {s.status === "stopped" && !s.finalized && (
        <button
          className="button primary"
          disabled={!!v.busy}
          onClick={() => void v.control("finish")}
        >
          Finalizar pedido
        </button>
      )}
    </section>
  );
}
