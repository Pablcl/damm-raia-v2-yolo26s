import {
  ArrowRight,
  Check,
  CheckCheck,
  ClipboardList,
  MapPin,
  PackageCheck,
} from "lucide-react";
import type { VerificationController } from "../useVerification";
import { EmptyState, percent, Progress, SectionTitle, Status } from "./ui";

export function Metrics({ v }: { v: VerificationController }) {
  const expected = v.order?.items.reduce((sum, i) => sum + i.quantity, 0) ?? 0;
  const totalProducts = new Set(v.order?.items.map((i) => i.sku)).size;
  const values = [
    {
      label: "Cajas contadas",
      value: v.session?.total_detected ?? "—",
      sub: expected ? `de ${expected} esperadas` : "",
    },
    {
      label: "Productos listos",
      value: v.session ? v.session.completed_products : "—",
      sub: totalProducts ? `de ${totalProducts} productos` : "",
    },
    {
      label: "Pedido completado",
      value: v.session ? percent(v.session.preparation_progress) : "0%",
      sub: v.session?.result ?? "",
    },
    {
      label: "Errores detectados",
      value: v.session?.error_alerts ?? v.session?.active_alerts ?? "—",
      sub: v.session?.review_alerts
        ? `${v.session.review_alerts} avisos por comprobar`
        : "",
      alert: !!(v.session?.error_alerts ?? v.session?.active_alerts),
    },
  ];
  return (
    <div className="metrics-strip">
      {values.map((m, i) => (
        <div className={`metric ${m.alert ? "has-alert" : ""}`} key={m.label}>
          <span className="metric-index">0{i + 1}</span>
          <div>
            <span className="metric-label">{m.label}</span>
            <div className="metric-value">
              {m.value}
              <small>{m.sub}</small>
            </div>
          </div>
          {i === 2 && (
            <svg className="mini-ring" viewBox="0 0 40 40" aria-hidden="true">
              <circle cx="20" cy="20" r="16" />
              <circle
                cx="20"
                cy="20"
                r="16"
                strokeDasharray={`${(v.session?.preparation_progress ?? 0) * 100.5} 100.5`}
                transform="rotate(-90 20 20)"
              />
            </svg>
          )}
        </div>
      ))}
    </div>
  );
}
function toneFor(status: string) {
  return status === "Correcto"
    ? "success"
    : ["Exceso", "Referencia incorrecta", "Cantidad insuficiente"].includes(
          status,
        )
      ? "danger"
      : status === "Requiere revisión"
        ? "amber"
        : status === "En proceso"
          ? "teal"
          : "muted";
}
export function OrderBoard({ v }: { v: VerificationController }) {
  const rows =
    v.session?.rows ??
    v.order?.items.map((i) => ({
      ...i,
      detected: 0,
      difference: -i.quantity,
      status: "Pendiente",
    })) ??
    [];
  return (
    <section className="order-board">
      <SectionTitle
        eyebrow="TRAZABILIDAD DEL PEDIDO"
        title="Pedido"
        action={
          v.order ? (
            <span className="order-id">
              {v.order.order_id}
              <ClipboardList size={14} />
            </span>
          ) : undefined
        }
      />
      {rows.length ? (
        <>
          <div className="order-table-wrap">
            <table>
              <thead>
                <tr>
                  <th>N.º</th>
                  <th>Producto / código</th>
                  <th>Dónde recogerlo</th>
                  <th>Cajas pedidas</th>
                  <th>Cajas contadas</th>
                  <th>Diferencia</th>
                  <th>Estado</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row, index) => {
                  const product = v.products.find((p) => p.sku === row.sku);
                  const isCurrent =
                    !!v.session?.check_sequence && index === v.session.current;
                  return (
                    <tr
                      key={row.sequence}
                      className={isCurrent ? "current-row" : ""}
                    >
                      <td>
                        <span className="row-number">
                          {String(row.sequence).padStart(2, "0")}
                          {isCurrent && <i />}
                        </span>
                      </td>
                      <td>
                        <div className="product-cell">
                          <span
                            className="product-avatar"
                            style={
                              {
                                "--product-color": product?.color ?? "#6e8172",
                              } as React.CSSProperties
                            }
                          >
                            {row.product.slice(0, 1)}
                          </span>
                          <div>
                            <strong>{row.product}</strong>
                            <small>{row.sku}</small>
                          </div>
                        </div>
                      </td>
                      <td>
                        <span className="location-cell">
                          <MapPin size={12} />
                          {row.picking_location}
                        </span>
                      </td>
                      <td>{row.quantity}</td>
                      <td>
                        <b>{row.detected}</b>
                      </td>
                      <td
                        className={
                          row.difference > 0 ? "danger-text" : "muted-text"
                        }
                      >
                        {row.difference > 0 ? "+" : ""}
                        {row.difference}
                      </td>
                      <td>
                        <Status tone={toneFor(row.status)}>{row.status}</Status>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <EmptyState icon={ClipboardList} title="Sin pedido">
          Carga un pedido para ver sus líneas.
        </EmptyState>
      )}
    </section>
  );
}
