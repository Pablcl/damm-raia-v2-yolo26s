import {
  Activity,
  ArrowDownLeft,
  ArrowUpRight,
  CheckCircle2,
  ChevronRight,
  ShieldCheck,
  TriangleAlert,
} from "lucide-react";
import { useState } from "react";
import type { VerificationController } from "../useVerification";
import type { Activity as ActivityType } from "../types";
import { clock, EmptyState, SectionTitle, Status } from "./ui";

function eventText(event: ActivityType, v: VerificationController) {
  const product =
    v.products.find((p) => p.sku === event.sku)?.product ?? event.sku ?? "";
  return (
    event.message ??
    event.reason ??
    {
      placed: `${product} depositada`,
      removed: `${product} retirada`,
      uncertain: "Detección pendiente de revisión",
    }[event.kind] ??
    event.kind
  );
}
export function Incidents({
  v,
  compact = false,
  onExpand,
}: {
  v: VerificationController;
  compact?: boolean;
  onExpand?: () => void;
}) {
  const [filter, setFilter] = useState("active");
  const all = v.session?.alerts ?? [];
  const alerts = all.filter(
    (a) =>
      filter === "all" ||
      a.status === (filter === "active" ? "activa" : "resuelta"),
  );
  return (
    <section
      className={`incidents-panel ${compact ? "compact-incidents" : ""}`}
    >
      <SectionTitle
        eyebrow={compact ? "ATENCIÓN OPERATIVA" : "CONTROL DE INCIDENCIAS"}
        title={
          compact
            ? v.session?.active_alerts
              ? "Errores detectados"
              : "Sin problemas pendientes"
            : "Problemas encontrados"
        }
        action={
          compact ? (
            <button
              className="icon-button"
              aria-label="Ver todas las incidencias"
              onClick={onExpand}
            >
              <ArrowUpRight size={17} />
            </button>
          ) : (
            <Status tone={v.session?.active_alerts ? "amber" : "success"}>
              {v.session?.active_alerts ?? 0} pendientes
            </Status>
          )
        }
      />
      {!compact && (
        <div className="filter-tabs" role="group" aria-label="Filtrar alertas">
          {[
            ["active", "Pendientes"],
            ["resolved", "Resueltos"],
            ["all", "Todos"],
          ].map(([key, label]) => (
            <button
              key={key}
              className={filter === key ? "selected" : ""}
              onClick={() => setFilter(key)}
            >
              {label}
              <span>
                {key === "all"
                  ? all.length
                  : all.filter(
                      (a) =>
                        a.status === (key === "active" ? "activa" : "resuelta"),
                    ).length}
              </span>
            </button>
          ))}
        </div>
      )}
      {alerts.length ? (
        <div className="incident-list">
          {(compact ? alerts.slice(-3) : alerts)
            .slice()
            .reverse()
            .map((a) => (
              <article
                className={`incident ${a.status === "resuelta" ? "resolved" : ""}`}
                key={a.id}
              >
                <span className="incident-icon">
                  {a.status === "resuelta" ? (
                    <CheckCircle2 size={17} />
                  ) : (
                    <TriangleAlert size={17} />
                  )}
                </span>
                <div>
                  <div className="incident-meta">
                    <span>
                      {a.kind === "uncertain"
                        ? "Revisión necesaria"
                        : a.status === "resuelta"
                          ? "Incidencia corregida"
                          : "Atención requerida"}
                    </span>
                    <time>{clock(a.time)}</time>
                  </div>
                  <h3>{a.message}</h3>
                  <p>
                    {a.product}
                    {a.sku && ` · ${a.sku}`}
                    {a.picking_location && ` · ${a.picking_location}`}
                  </p>
                  {a.expected != null && (
                    <p>
                      {a.detected ?? 0} detectadas / {a.expected} esperadas
                    </p>
                  )}
                  {a.status === "activa" &&
                    ["uncertain", "removal"].includes(a.kind) && (
                      <button
                        className="inline-link"
                        disabled={!!v.busy}
                        onClick={() => void v.control("review", a.id)}
                      >
                        Confirmar revisión física
                        <ChevronRight size={12} />
                      </button>
                    )}
                </div>
              </article>
            ))}
        </div>
      ) : (
        <EmptyState
          icon={ShieldCheck}
          title={
            filter === "resolved"
              ? "Sin problemas resueltos"
              : "Sin problemas pendientes"
          }
        >
          {v.session ? "" : ""}
        </EmptyState>
      )}
    </section>
  );
}
export function ActivityLog({ v }: { v: VerificationController }) {
  const events = v.session?.events ?? [];
  return (
    <section className="activity-panel">
      <SectionTitle
        eyebrow="TRAZA DE LA SESIÓN"
        title="Qué ha pasado"
        action={<span className="count-badge">{events.length} eventos</span>}
      />
      {events.length ? (
        <div className="event-list">
          {events
            .slice()
            .reverse()
            .map((event, index) => (
              <div className={`event-row event-${event.kind}`} key={index}>
                <time>{clock(event.time)}</time>
                <span className="event-icon">
                  {event.kind === "placed" ? (
                    <ArrowDownLeft size={15} />
                  ) : event.kind === "removed" ? (
                    <ArrowUpRight size={15} />
                  ) : event.kind === "uncertain" ? (
                    <TriangleAlert size={14} />
                  ) : (
                    <CheckCircle2 size={14} />
                  )}
                </span>
                <div>
                  <strong>{eventText(event, v)}</strong>
                  {event.box_id != null && (
                    <small>Identidad de caja #{event.box_id}</small>
                  )}
                </div>
              </div>
            ))}
        </div>
      ) : (
        <EmptyState icon={Activity} title="Sin actividad"></EmptyState>
      )}
    </section>
  );
}
